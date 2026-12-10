#include <iostream>
#include "inference/generate.hpp"
#include "model/arch/registry.hpp"
#include "transition_model.hpp"

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

// Generated ids follow `sequence` and start it again where ignore_eos masks the EOS after it: every other score is then 0, and a tie takes the lowest id, 1.
void check(const std::vector<uint32_t>& sequence, const std::string& stop, int limit, const std::string& expected, size_t generated,
           size_t fed, bool ignore_eos = false) {
    auto weights = transition_model(sequence);
    bpe::Tokenizer tok(weights);
    infer::Model model(infer::gguf_weights(weights));
    model.set_threads(1);
    infer::Sampling gp;
    gp.temp = 0;
    gp.max_tokens = limit;
    if (!stop.empty()) gp.stop = {stop};
    gp.ignore_eos = ignore_eos;
    infer::RNG rng;
    std::vector<float> logits(tok.vocab.size(), 0);
    logits[sequence.empty() ? 0 : sequence.front()] = 1;
    std::string text;
    size_t calls = 0;
    auto ids = infer::generate(model, tok, gp, rng, logits, [&](const std::string& piece) {
        require(size_t(model.n_tokens()) == calls, "text was not delivered before the next model step");
        ++calls;
        text += piece;
    });
    require(text == expected, "displayed bytes changed");
    require(ids.size() == generated && size_t(model.n_tokens()) == fed, "stop/EOS/token-limit accounting changed");
    for (size_t i = 0; i < ids.size(); ++i) require(ids[i] == sequence[i % sequence.size()], "generated IDs changed");
}

int main() {
    try {
        check({1, 2, 3, 4}, "", 8, "A\xc3\xa9Z", 4, 4);
        check({1, 2, 3, 4}, "\xc3\xa9", 8, "A\xc3\xa9", 3, 2);
        check({1, 2, 3, 4}, "", 2, "A\xc3", 2, 1);
        check({}, "", 8, "", 0, 0);
        check({1}, "", 0, "", 0, 0);
        // With ignore_eos the reply runs to its limit, and a stop text still ends it, here one reached only past the masked EOS.
        check({1, 2, 3, 4}, "", 8, "A\xc3\xa9ZA\xc3\xa9Z", 8, 7, true);
        check({1, 2, 3, 4}, "ZA", 8, "A\xc3\xa9ZA", 5, 4, true);
        auto weights = transition_model({1});
        bpe::Tokenizer tok(weights);
        infer::Model model(infer::gguf_weights(weights));
        model.set_threads(1);
        infer::Sampling gp;
        gp.temp = 0;
        infer::RNG rng;
        std::vector<float> logits(tok.vocab.size(), 0);
        logits[1] = 1;
        bool threw = false;
        try {
            infer::generate(model, tok, gp, rng, logits, [](const std::string&) {
                throw std::runtime_error("consumer failure");
            });
        } catch (const std::runtime_error& e) { threw = std::string(e.what()) == "consumer failure"; }
        require(threw && model.n_tokens() == 0, "consumer failure continued generation");
        auto ids = infer::generate(model, tok, gp, rng, logits);
        require(ids == std::vector<uint32_t>{1}, "generation without output callback failed");
        std::cout << "generation stream: early delivery, UTF-8, stop/EOS, ignore_eos and consumer failures pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
