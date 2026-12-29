// The disk tier's store alone (server::DiskStore, docs/design/DISK-TIER.md): entries written and read back bit for bit, checked, swept, adopted and refused.
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "backends/cpu/cpu_backend.hpp"
#include "core/crc32c.hpp"
#include "core/file_sync.hpp"
#include "server/disk_store.hpp"
#include "server/disk_tier.hpp"
#include "waits.hpp"

namespace {

size_t checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

namespace fs = std::filesystem;
constexpr size_t kSlab = size_t(1) << 20;
// Windows keeps no directory to flush, so a durable write is one call there and two elsewhere.
#if defined(_WIN32)
constexpr uint64_t kDirectorySyncs = 0;
#else
constexpr uint64_t kDirectorySyncs = 1;
#endif

// Whether entry `key`'s file is in place in the store's directory.
bool in_place(const server::DiskStore& store, uint64_t key) {
    return fs::exists(store.directory() / ("entry-" + std::to_string(key) + ".kv"));
}

// Runs of these byte counts over fresh host-visible slabs, filled from `seed` (or zero).
std::vector<server::StoreRun> runs_of(backend::CpuBackend& cpu, const std::vector<size_t>& bytes, uint32_t seed) {
    std::vector<server::StoreRun> runs;
    for (size_t b : bytes) {
        server::StoreRun r;
        r.bytes = b;
        for (size_t at = 0; at < b; at += kSlab) {
            r.slabs.push_back(cpu.alloc(kSlab, backend::Memory::host_visible));
            auto* p = (uint8_t*)const_cast<void*>(r.slabs.back()->host_ptr());
            for (size_t i = 0; i < kSlab; ++i) {
                seed = seed * 1664525u + 1013904223u;
                p[i] = seed ? (uint8_t)(seed >> 24) : 0;
            }
        }
        runs.push_back(std::move(r));
    }
    return runs;
}

std::vector<uint8_t> bytes_of(const std::vector<server::StoreRun>& runs) {
    std::vector<uint8_t> out;
    for (const auto& r : runs)
        for (size_t at = 0; at < r.bytes; at += kSlab) {
            const auto* p = (const uint8_t*)r.slabs[at / kSlab]->host_ptr();
            out.insert(out.end(), p, p + std::min(kSlab, r.bytes - at));
        }
    return out;
}

// A call's outcome.
struct Outcome {
    bool ok = false;
    std::string error;
};
// A store call's answer, waited for as long as a disk may take (`within_disk_wait`), so a call that never ends fails the test instead of hanging it; the promise outlives the wait, as a late answer still sets it.
struct Call {
    std::shared_ptr<std::promise<Outcome>> p = std::make_shared<std::promise<Outcome>>();
    std::future<Outcome> f = p->get_future();
    server::DiskStore::Done done() const {
        auto q = p;
        return [q](bool ok, const std::string& e) { q->set_value({ok, e}); };
    }
    Outcome wait() {
        within_disk_wait([&] { return f.wait_for(std::chrono::milliseconds(20)) == std::future_status::ready; }, "a store call ended");
        return f.get();
    }
};
Outcome wait_put(server::DiskStore& store, uint64_t& key, std::string blob, std::vector<server::StoreRun> runs) {
    Call c;
    key = store.put(std::move(blob), std::move(runs), kSlab, c.done());
    return c.wait();
}
Outcome wait_get(server::DiskStore& store, uint64_t key, std::vector<server::StoreRun> runs) {
    Call c;
    store.get(key, std::move(runs), kSlab, c.done());
    return c.wait();
}

std::array<uint8_t, 32> identity(uint8_t v) {
    std::array<uint8_t, 32> id{};
    id.fill(v);
    return id;
}

std::vector<fs::path> servers(const fs::path& root) {
    std::vector<fs::path> v;
    for (const auto& e : fs::directory_iterator(root))
        if (e.is_directory()) v.push_back(e.path());
    return v;
}

void age(const fs::path& file, int hours) {
    fs::last_write_time(file, fs::file_time_type::clock::now() - std::chrono::hours(hours));
}

} // namespace

int main(int argc, char** argv) {
    // As a child of the test: hold directory argv[2]'s lock until a file named stop appears in it, or `kDiskWait` has passed, so a test that failed before writing stop leaves no process behind.
    // The directory's name is written whole and then renamed into place, so the test never reads it half written.
    if (argc == 3 && std::string(argv[1]) == "hold") {
        const fs::path dir = fs::u8path(argv[2]);
        server::DiskStore::Options o;
        o.root = argv[2];
        server::DiskStore held(o, identity(9));
        std::ofstream(dir / "held.tmp") << held.directory().u8string();
        fs::rename(dir / "held.tmp", dir / "held");
        const auto until = std::chrono::steady_clock::now() + kDiskWait;
        while (!fs::exists(dir / "stop") && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return 0;
    }
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-disk-store-test DIRECTORY");
        const fs::path base = fs::u8path(argv[1]);
        fs::remove_all(base);
        fs::create_directories(base);
        backend::CpuBackend cpu;
        require(core::crc32c(0, "123456789", 9) == 0xE3069283u, "CRC32C of the standard check string");

        // An entry of two runs over several slabs, not whole slabs, read back bit for bit with its blob, its file the size its layout gives; with keep it outlives the store, marked kept.
        const fs::path root = base / "root";
        const std::vector<size_t> layout{3 * kSlab + 12345, 5 * kSlab + 7};
        const auto written = runs_of(cpu, layout, 1);
        const std::vector<uint8_t> want = bytes_of(written);
        uint64_t key = 0;
        fs::path kept_dir;
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.keep = true;
            server::DiskStore store(o, identity(1));
            std::cout << "disk-store: writes " << (store.direct() ? "around" : "through") << " the file cache\n";
#if !defined(_WIN32)
            require(fs::status(store.directory()).permissions() == fs::perms::owner_all, "the store's directory is not its owner's alone");
#endif
            // A write makes its file durable and then its directory, each through core::sync_handle, the one owner of the strongest flush a system has.
            const uint64_t synced = core::sync_calls();
            const Outcome put = wait_put(store, key, "the blob", written);
            require(put.ok, "an entry was not written: " + put.error);
            require(core::sync_calls() - synced == 1 + kDirectorySyncs, "a write did not flush its file and its directory through core/file_sync.hpp");
            require(in_place(store, key), "a written entry is not there");
            // The file's bytes at this version of the layout: a change to them without a new DiskStore::kVersion would let a server read another build's entries wrongly, so one that moves this digest moves the version with it.
            {
                std::ifstream in(store.directory() / ("entry-" + std::to_string(key) + ".kv"), std::ios::binary);
                const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                core::Sha sha(true);
                sha.update(bytes.data(), bytes.size());
                require(sha.hex() == "d978911acebafc8fdbc2acc611839ddeeddeab47d068b78a7056a1e16c83319b", "an entry file's bytes are " + sha.hex() + ", not those of layout version 2: bump DiskStore::kVersion with the layout");
            }
            require(fs::file_size(store.directory() / ("entry-" + std::to_string(key) + ".kv")) == server::DiskStore::file_bytes(8, layout),
                    "an entry's file is not the size its layout gives");
            auto back = runs_of(cpu, layout, 0);
            const Outcome got = wait_get(store, key, back);
            require(got.ok && bytes_of(back) == want, "an entry read back differs: " + got.error);
            // The same payload out of memory laid out in other runs (StoreRun::offset): the two devices' bytes each cut in three, written under the layout of two, are the first entry's file byte for byte, and read back into four pieces of other sizes.
            {
                const auto piece = [](const server::StoreRun& of, size_t offset, size_t bytes) {
                    server::StoreRun r;
                    r.slabs = of.slabs;
                    r.offset = offset;
                    r.bytes = bytes;
                    return r;
                };
                const size_t a = layout[0], b = layout[1];
                const std::vector<server::StoreRun> cut{piece(written[0], 0, kSlab + 7), piece(written[0], kSlab + 7, kSlab), piece(written[0], 2 * kSlab + 7, a - 2 * kSlab - 7),
                                                        piece(written[1], 0, 5), piece(written[1], 5, 4 * kSlab), piece(written[1], 4 * kSlab + 5, b - 4 * kSlab - 5)};
                uint64_t pieces = 0;
                Call wrote;
                pieces = store.put("the blob", cut, kSlab, wrote.done(), layout);
                require(wrote.wait().ok, "an entry was not written from runs at offsets");
                const auto file = [&](uint64_t k) {
                    std::ifstream in(store.directory() / ("entry-" + std::to_string(k) + ".kv"), std::ios::binary);
                    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                };
                require(file(pieces) == file(key), "an entry written from runs at offsets is another file than the same payload written whole");
                auto back = runs_of(cpu, layout, 0);
                const std::vector<server::StoreRun> into{piece(back[0], 0, 3), piece(back[0], 3, a - 3), piece(back[1], 0, 2 * kSlab + 1), piece(back[1], 2 * kSlab + 1, b - 2 * kSlab - 1)};
                Call read;
                store.get(pieces, into, kSlab, read.done(), layout);
                require(read.wait().ok && bytes_of(back) == want, "an entry read into runs at offsets differs");
                bool refused = false;
                try {
                    store.get(pieces, {piece(back[0], 0, a)}, kSlab, [](bool, const std::string&) {}, layout);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                require(refused, "runs that do not add up to the layout were taken");
                store.evict(pieces);
            }
            // Another layout is refused and the entry deleted.
            uint64_t other_key = 0;
            require(wait_put(store, other_key, "x", runs_of(cpu, {kSlab}, 2)).ok, "a second entry was not written");
            require(!wait_get(store, other_key, runs_of(cpu, {kSlab + 1}, 0)).ok && !in_place(store, other_key), "an entry read into another layout was not refused and deleted");
            // A missing entry is refused.
            require(!wait_get(store, 999, runs_of(cpu, {kSlab}, 0)).ok, "a missing entry was read");
            // A write cancelled while queued behind another is not kept.
            uint64_t first = 0, second = 0;
            Call c1, c2;
            first = store.put("a", runs_of(cpu, {16 * kSlab}, 3), kSlab, c1.done());
            second = store.put("b", runs_of(cpu, {kSlab}, 4), kSlab, c2.done());
            require(store.cancel(second), "a queued write was not found to cancel");
            const Outcome o1 = c1.wait(), o2 = c2.wait();
            require(o1.ok && !o2.ok && o2.error == "cancelled" && !in_place(store, second) && !fs::exists(store.directory() / ("entry-" + std::to_string(second) + ".tmp")),
                    "a cancelled write left something: " + o2.error);
            store.evict(first);
            require(!in_place(store, first) && !fs::exists(store.directory() / ("entry-" + std::to_string(first) + ".kv")), "an evicted entry is still there");
            kept_dir = store.directory();
        }
        require(fs::exists(kept_dir / "kept") && fs::exists(kept_dir / ("entry-" + std::to_string(key) + ".kv")), "a store with keep did not leave its entries");

        // An entry's identity follows what can change a history's bits, not the revision built: two builds of one numerics fingerprint are one identity, two fingerprints are two.
        const auto facts = [](const char* revision, const char* numerics, const char* compiler = "cc 1") {
            server::BuildFacts b;
            b.revision = revision;
            b.numerics = numerics;
            b.compiler = compiler;
            b.flags = "-O2";
            return b;
        };
        require(server::disk_identity("digest", "layout", facts("g111111111111", "aaaa")) == server::disk_identity("digest", "layout", facts("g222222222222", "aaaa")),
                "an entry's identity changes with the revision built, the numerics fingerprint being the same");
        require(server::disk_identity("digest", "layout", facts("g111111111111", "aaaa")) != server::disk_identity("digest", "layout", facts("g111111111111", "bbbb")),
                "an entry's identity is the same for two numerics fingerprints");

        // A store leaves its identity's text in its directory, and one that meets a kept directory of another identity names the components that differ: none for another revision, the fingerprint for other numerics.
        {
            const fs::path named = base / "named";
            const auto make = [&](const server::BuildFacts& facts, uint8_t id, bool put = false) {
                server::DiskStore::Options o;
                o.root = named.u8string();
                o.keep = true;
                o.identity = server::disk_identity("digest", "layout", facts);
                server::DiskStore s(o, identity(id));
                uint64_t key = 0;
                if (put) require(wait_put(s, key, "a", runs_of(cpu, {kSlab}, 3)).ok, "a kept directory's entry was not written");
                return s.refused();
            };
            require(make(facts("g111111111111", "aaaa"), 1, true).empty(), "a store alone refused a directory");
            require(make(facts("g222222222222", "aaaa"), 1).empty(), "a store of another revision and the same numerics refused the kept directory");
            const std::vector<std::string> differing = make(facts("g222222222222", "bbbb", "cc 2"), 2);
            // The refusal says what the directory holds, which turns compute again (P4's clause).
            require(differing.size() == 1 && differing[0].rfind("its compiler, numerics differing from this server's; its 1 entry, ", 0) == 0 && differing[0].find(" MiB, computed again where a turn needs them") != std::string::npos,
                    "a store of other numerics and another compiler said " + (differing.empty() ? std::string("nothing") : differing[0]));
            // The build's own facts carry its fingerprint and, beside the compiler, the configuration built.
            const server::BuildFacts own = server::build_facts();
            require(own.numerics.size() == 64 && own.flags.find("; ") != std::string::npos && !own.compiler.empty(),
                    "the build's facts are numerics '" + own.numerics + "', flags '" + own.flags + "', compiler '" + own.compiler + "'");
            fs::remove_all(named);
            // A kept directory whose entries came with no identity beside them, as a build before identities were kept left it, is said to be that.
            {
                server::DiskStore::Options o;
                o.root = named.u8string();
                o.keep = true;
                server::DiskStore old(o, identity(1));
                uint64_t k = 0;
                require(wait_put(old, k, "x", runs_of(cpu, {kSlab}, 2)).ok, "an entry without an identity beside it was not written");
            }
            require(make(facts("g111111111111", "aaaa"), 1) == std::vector<std::string>{"written by a build that kept no identity beside its entries"},
                    "a kept directory without an identity was not said to be one");
            fs::remove_all(named);
        }

        // Another identity under keep adopts nothing and removes what it cannot read; the same identity adopts the entry, which reads back, and a store without keep removes its directory at exit.
        const fs::path copy = base / "copy";
        fs::copy(root, copy, fs::copy_options::recursive);
        {
            server::DiskStore::Options o;
            o.root = copy.u8string();
            o.keep = true;
            server::DiskStore other(o, identity(2));
            require(other.adopted().empty() && servers(copy).size() == 1, "a store of another identity adopted an entry or left the directory");
        }
        fs::remove_all(copy);
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.keep = true;
            server::DiskStore again(o, identity(1));
            require(again.adopted().size() == 1 && again.adopted()[0].blob == "the blob" && again.adopted()[0].run_bytes == layout && !fs::exists(kept_dir),
                    "the same identity did not adopt the entry");
            auto back = runs_of(cpu, layout, 0);
            require(wait_get(again, again.adopted()[0].key, back).ok && bytes_of(back) == want, "an adopted entry read back differs");
            // A payload byte flipped on disk fails its checksum and deletes the entry; a truncated file is refused.
            uint64_t k2 = 0, k3 = 0;
            require(wait_put(again, k2, "c", runs_of(cpu, layout, 5)).ok && wait_put(again, k3, "d", runs_of(cpu, layout, 6)).ok, "entries to damage were not written");
            const fs::path f2 = again.directory() / ("entry-" + std::to_string(k2) + ".kv"), f3 = again.directory() / ("entry-" + std::to_string(k3) + ".kv");
            {
                std::fstream f(f2, std::ios::in | std::ios::out | std::ios::binary);
                f.seekp((std::streamoff)(server::DiskStore::kAlign + 5 * kSlab));
                f.put('\x7f');
            }
            const Outcome flipped = wait_get(again, k2, runs_of(cpu, layout, 0));
            require(!flipped.ok && flipped.error.find("checksum") != std::string::npos && !in_place(again, k2) && !fs::exists(f2), "a flipped byte was not caught: " + flipped.error);
            fs::resize_file(f3, server::DiskStore::kAlign + kSlab);
            require(!wait_get(again, k3, runs_of(cpu, layout, 0)).ok && !in_place(again, k3), "a truncated entry was read");
            kept_dir = again.directory();
        }
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            server::DiskStore plain(o, identity(1));
            require(plain.adopted().empty(), "a store without keep adopted an entry");
            kept_dir = plain.directory();
        }
        require(!fs::exists(kept_dir), "a store without keep left its directory");

        // A crashed server's directory, its lock file unlocked, with a temporary file and an entry in it, is removed by the next start; a kept one is kept until it passes the age limit, and adoption leaves out entries past it.
        // A directory with no lock file yet is a server's between making it and locking it (issue 1507), and the sweep leaves it until it passes the age limit.
        fs::remove_all(root);
        for (const char* d : {"server-1-1", "server-2-2", "server-3-3", "server-4-4"}) fs::create_directories(root / d);
        for (const char* d : {"server-1-1", "server-2-2", "server-3-3"}) std::ofstream(root / d / "lock") << "";
        std::ofstream(root / "server-1-1" / "entry-1.tmp") << "torn";
        std::ofstream(root / "server-1-1" / "entry-2.kv") << "junk";
        std::ofstream(root / "server-2-2" / "kept") << "\n";
        std::ofstream(root / "server-3-3" / "kept") << "\n";
        age(root / "server-3-3" / "kept", 48);
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.max_age = 24 * 3600;
            server::DiskStore store(o, identity(1));
            require(!fs::exists(root / "server-1-1") && fs::exists(root / "server-2-2") && !fs::exists(root / "server-3-3"),
                    "the sweep did not remove a crashed directory and an expired kept one, keeping a young kept one");
            require(fs::exists(root / "server-4-4") && !fs::exists(root / "server-4-4" / "lock"), "the sweep removed a directory whose server has not locked it yet, or made its lock file");
        }
        fs::remove_all(root);
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.keep = true;
            uint64_t young = 0, old = 0;
            {
                server::DiskStore s(o, identity(1));
                require(wait_put(s, young, "young", runs_of(cpu, {kSlab}, 7)).ok && wait_put(s, old, "old", runs_of(cpu, {kSlab}, 8)).ok, "entries to age were not written");
                age(s.directory() / ("entry-" + std::to_string(old) + ".kv"), 48);
            }
            o.max_age = 24 * 3600;
            server::DiskStore s(o, identity(1));
            // The store adopts both and says when each was last used: whether an old file goes is decided over what the files hold, where one stands below another (DiskTier::adopt).
            require(s.adopted().size() == 2, "adoption left a file out by its own age");
            for (const auto& a : s.adopted())
                require((fs::file_time_type::clock::now() - a.used > std::chrono::hours(24)) == (a.blob == "old"), "an adopted entry's last use is not its file's");
        }

        // Another build's entries (docs/design/DISK-TIER.md, Adopting another build's entries): adopted unproved only where asked and only where the build alone differs.
        // An unproved entry reads as the bytes written, stays unproved across a restart, and once claimed is this build's own.
        fs::remove_all(root);
        {
            const auto text = [](const std::string& numerics, const std::string& model) {
                server::BuildFacts f;
                f.numerics = numerics;
                f.compiler = "c";
                f.flags = "f";
                f.shaders = "s";
                f.libm = "l";
                return server::disk_identity(model, "layout", f);
            };
            const auto open = [&](const std::string& t, bool proved) {
                server::DiskStore::Options o;
                o.root = root.u8string();
                o.keep = true;
                o.identity = t;
                o.proved = proved;
                return std::make_unique<server::DiskStore>(o, server::DiskStore::identity_of(t));
            };
            const std::string before = text("aaaa", "m"), after = text("bbbb", "m"), later = text("cccc", "m"), other = text("bbbb", "n");
            const auto left = runs_of(cpu, {kSlab + 99}, 21);
            const std::vector<uint8_t> left_bytes = bytes_of(left);
            const auto leave = [&] {
                fs::remove_all(root);
                uint64_t k = 0;
                auto s = open(before, false);
                require(wait_put(*s, k, "kept", left).ok, "an entry for another build to find was not written");
            };
            leave();
            {
                auto s = open(after, false);
                require(s->adopted().empty() && s->refused().size() == 1 && s->refused()[0].find("numerics") != std::string::npos, "a build that did not ask adopted another build's entry, or did not say what differs");
            }
            {
                // The refused directory stays until its age limit, so a server of the build that wrote it, a rollback, adopts its entry.
                auto s = open(before, false);
                require(s->adopted().size() == 1 && !s->adopted()[0].unproved, "a directory refused for its numerics was deleted, so a rollback to the build that wrote it found nothing");
            }
            leave();
            require(open(other, true)->adopted().empty(), "another model's entry was adopted unproved");
            leave();
            {
                auto s = open(after, true);
                require(s->adopted().size() == 1 && s->adopted()[0].unproved && s->adopted()[0].blob == "kept" && s->refused().empty(), "another build's entry was not adopted unproved where asked");
                auto back = runs_of(cpu, {kSlab + 99}, 22);
                require(wait_get(*s, s->adopted()[0].key, back).ok && bytes_of(back) == left_bytes, "an unproved entry did not read as the bytes written");
            }
            {
                // Left unclaimed, it is unproved again at the next start, by the identity kept beside it; claimed, its header is this build's.
                auto s = open(after, true);
                require(s->adopted().size() == 1 && s->adopted()[0].unproved, "an entry left unproved was lost or taken as proved at the next start");
                Call claimed;
                const uint64_t synced = core::sync_calls();
                s->claim(s->adopted()[0].key, claimed.done());
                require(claimed.wait().ok, "an unproved entry was not claimed");
                require(core::sync_calls() - synced == 1 + kDirectorySyncs, "a claim did not flush its file and its directory through core/file_sync.hpp");
                auto back = runs_of(cpu, {kSlab + 99}, 23);
                require(wait_get(*s, s->adopted()[0].key, back).ok && bytes_of(back) == left_bytes, "a claimed entry did not read as the bytes written");
            }
            {
                auto s = open(after, false);
                require(s->adopted().size() == 1 && !s->adopted()[0].unproved, "a claimed entry is not this build's own at the next start");
            }
            {
                // A third build finds it written under the second, and it is unproved for that one again: each build proves for itself.
                auto s = open(later, true);
                require(s->adopted().size() == 1 && s->adopted()[0].unproved, "a build took an entry another build had proved as proved for itself");
            }
            // A claim cut short: the first build's entry, adopted unproved by the second, is left in the second's directory in each state a claim can leave its header in.
            // The checksum says which build's header is whole, and each of three builds starting next applies its own policy to that build's entry.
            const auto ids = [&](const std::string& t) { return server::DiskStore::identity_of(t); };
            const auto tag = [&](const std::string& t) {
                uint64_t n = 0;
                const auto id = ids(t);
                std::memcpy(&n, id.data(), sizeof n);
                return n | 1;
            };
            enum class State { unclaimed, identity_only, checksum_only, claimed, neither };
            const auto leave_as = [&](State state) {
                leave();
                { auto s = open(after, true); }
                fs::path file;
                for (const fs::path& d : servers(root))
                    for (const auto& e : fs::directory_iterator(d))
                        if (e.path().extension() == ".kv") file = e.path();
                require(!file.empty(), "no unproved entry was left to tear");
                std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
                std::vector<uint8_t> head(72);
                f.read((char*)head.data(), 72);
                uint64_t blob, chunk_count;
                uint32_t runs;
                std::memcpy(&blob, head.data() + 52, 8);
                std::memcpy(&runs, head.data() + 60, 4);
                head.resize(72 + 8 * (size_t)runs);
                f.seekg(0);
                f.read((char*)head.data(), (std::streamsize)head.size());
                std::memcpy(&chunk_count, head.data() + 64 + 8 * (size_t)runs, 8);
                const size_t end = 72 + 8 * (size_t)runs + 4 * (size_t)chunk_count + (size_t)blob;
                head.resize(end + 4);
                f.seekg(0);
                f.read((char*)head.data(), (std::streamsize)head.size());
                const auto mine = ids(after);
                std::vector<uint8_t> claimed = head;
                std::memcpy(claimed.data() + 20, mine.data(), 32);
                uint32_t crc = core::crc32c(0, claimed.data(), end);
                if (state == State::neither) crc ^= 0x5a5a5a5au;
                if (state == State::identity_only || state == State::claimed || state == State::neither) {
                    f.seekp(20);
                    f.write((const char*)mine.data(), 32);
                }
                if (state == State::checksum_only || state == State::claimed || state == State::neither) {
                    f.seekp((std::streamoff)end);
                    f.write((const char*)&crc, 4);
                }
            };
            struct Row {
                State state;
                int owner;   // the build whose header is whole: 0 the first, 1 the second, -1 neither
            };
            for (const Row& row : {Row{State::unclaimed, 0}, Row{State::identity_only, 0}, Row{State::checksum_only, 1}, Row{State::claimed, 1}, Row{State::neither, -1}}) {
                // The first build and the second start as they do by default, the third asks for other builds' entries.
                for (int start = 0; start < 3; ++start) {
                    leave_as(row.state);
                    auto s = open(start == 0 ? before : start == 1 ? after : later, start == 2);
                    const std::string at = ", header state " + std::to_string((int)row.state) + " met by build " + std::to_string(start);
                    if (row.owner < 0 || (start < 2 && start != row.owner)) {
                        require(s->adopted().empty(), "an entry of no build or of another was adopted by a build that did not ask" + at);
                        continue;
                    }
                    require(s->adopted().size() == 1 && s->adopted()[0].unproved == (start == 2) && (start < 2 || s->adopted()[0].from == tag(row.owner ? after : before)),
                            "an entry was not adopted as its own build's by that build, or unproved as that build's by a third" + at);
                    auto back = runs_of(cpu, {kSlab + 99}, 24);
                    require(wait_get(*s, s->adopted()[0].key, back).ok && bytes_of(back) == left_bytes, "an entry settled after a claim cut short did not read as the bytes written" + at);
                }
            }
            // A step that fails is not a bad entry: the entry stays where it was for a later start, and a claim whose header did not reach the disk leaves the entry read as before.
            const auto failing = [&](const std::string& t, const char* step) {
                server::DiskStore::Options o;
                o.root = root.u8string();
                o.keep = true;
                o.identity = t;
                o.proved = true;
                o.fault = [step](const char* s) { return std::string(s) == step; };
                return std::make_unique<server::DiskStore>(o, server::DiskStore::identity_of(t));
            };
            {
                leave();
                require(failing(after, "provenance")->adopted().empty(), "an entry was adopted unproved with no identity kept beside it");
                auto s = open(after, true);
                require(s->adopted().size() == 1 && s->adopted()[0].unproved, "an entry whose identity could not be kept beside it was lost");
            }
            {
                leave_as(State::identity_only);
                require(failing(later, "repair")->adopted().empty(), "an entry whose header could not be put right was adopted");
                auto s = open(later, true);
                require(s->adopted().size() == 1 && s->adopted()[0].unproved && s->adopted()[0].from == tag(before), "an entry whose header could not be put right at one start was lost for the next");
            }
            {
                leave();
                {
                    auto s = failing(after, "claim-sync");
                    require(s->adopted().size() == 1, "no unproved entry to claim");
                    Call claimed;
                    s->claim(s->adopted()[0].key, claimed.done());
                    const Outcome o = claimed.wait();
                    require(o.ok && !o.error.empty(), "a claim that did not reach the disk deleted its entry or reported nothing");
                    auto back = runs_of(cpu, {kSlab + 99}, 26);
                    require(wait_get(*s, s->adopted()[0].key, back).ok && bytes_of(back) == left_bytes, "an entry whose claim did not reach the disk did not read as the bytes written");
                }
                auto s = open(after, false);
                require(s->adopted().size() == 1 && !s->adopted()[0].unproved, "an entry whose claim's header was written was lost at the next start");
            }
        }

        // A request waits for a write by when the store last moved, so a file's flush that ended must count as a move before its directory's begins.
        {
            server::DiskStore* made = nullptr;
            std::chrono::steady_clock::time_point flushing{}, moved{};
            server::DiskStore::Options o;
            o.root = (base / "moves").u8string();
            o.fault = [&](const char* step) {
                if (std::string(step) == "sync") {
                    flushing = std::chrono::steady_clock::now();
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));   // Longer than any clock's tick.
                } else if (std::string(step) == "sync-directory") moved = made->write_moved().first;
                return false;
            };
            server::DiskStore store(o, identity(1));
            made = &store;
            uint64_t k = 0;
            const Outcome put = wait_put(store, k, "moves", runs_of(cpu, {kSlab + 99}, 27));
            require(put.ok && flushing.time_since_epoch().count() && moved > flushing, "a file's flush that ended was no move of the store when its directory's flush began: " + put.error);
        }

        // A write cancelled during its last chunk ends there, without the flush of a file that is then removed, which a slow disk can take long over.
        {
            std::promise<uint64_t> key;
            server::DiskStore* made = nullptr;
            bool cancelled = false, flushed = false;
            server::DiskStore::Options o;
            o.root = (base / "cancel-last").u8string();
            o.fault = [&, asked = key.get_future().share()](const char* step) {
                if (std::string(step) == "write") cancelled = made->cancel(asked.get());
                if (std::string(step) == "sync") flushed = true;
                return false;
            };
            server::DiskStore store(o, identity(1));
            made = &store;
            Call c;
            const uint64_t k = store.put("last", runs_of(cpu, {kSlab}, 28), kSlab, c.done());
            key.set_value(k);
            const Outcome put = c.wait();
            require(cancelled && !put.ok && put.error == "cancelled" && !in_place(store, k), "a write cancelled during its only chunk was kept: " + put.error);
            require(!flushed, "a write cancelled during its only chunk still flushed its file to the disk");
        }

        // A live server's directory is never touched: a child holds its lock while a store starts beside it.
        fs::remove_all(root);
        fs::create_directories(root);
        {
            const std::string exe = fs::absolute(fs::u8path(argv[0])).u8string();
            // The child writes nothing and keeps none of the test's output open, which CTest would otherwise wait on, and is told to stop however this case ends.
#if defined(_WIN32)
            const std::string command = "start \"\" /b \"" + exe + "\" hold \"" + root.u8string() + "\" >NUL 2>&1";
#else
            const std::string command = "\"" + exe + "\" hold \"" + root.u8string() + "\" >/dev/null 2>&1 </dev/null &";
#endif
            struct Stop {
                fs::path file;
                ~Stop() { std::ofstream(file) << "\n"; }
            } stop{root / "stop"};
            require(std::system(command.c_str()) == 0, "the child holding a lock did not start");
            // The name is read until it opens whole, since a scanner may hold the renamed file a moment on Windows and an empty name reads as a removed directory.
            std::string held;
            within_disk_wait(
                [&] {
                    std::ifstream in(root / "held");
                    if (in) std::getline(in, held);
                    return !held.empty();
                },
                "the child locked its directory");
            require(fs::exists(fs::u8path(held)), "the child's directory " + held + " is not there before a store starts beside it");
            {
                server::DiskStore::Options o;
                o.root = root.u8string();
                server::DiskStore beside(o, identity(1));
                require(fs::exists(fs::u8path(held)), "a store's sweep removed a live server's directory " + held);
            }
            std::ofstream(root / "stop") << "\n";
            within_a_minute([&] { return !fs::exists(fs::u8path(held)); }, "the child ended");
        }

        // The free-space floor stops a write, which leaves nothing.
        {
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.floor = uint64_t(1) << 62;
            server::DiskStore store(o, identity(1));
            uint64_t k = 0;
            const Outcome floor = wait_put(store, k, "e", runs_of(cpu, {kSlab}, 9));
            require(!floor.ok && floor.error.find("floor") != std::string::npos && !in_place(store, k), "the floor did not stop a write: " + floor.error);
        }
        // A read queued while a write of three chunks runs, each chunk held two seconds, is served between two of its chunks: it ends first, with its bytes, and the write still lands whole.
        {
            fs::remove_all(root);
            server::DiskStore::Options o;
            o.root = root.u8string();
            o.pace = std::chrono::milliseconds(2000);
            server::DiskStore store(o, identity(1));
            const auto small_runs = runs_of(cpu, {kSlab}, 10);
            const std::vector<uint8_t> small_bytes = bytes_of(small_runs);
            uint64_t small = 0;
            require(wait_put(store, small, "small", small_runs).ok, "an entry to read was not written");
            // The order the two calls end in, kept beside the answers so a late answer still has somewhere to go.
            struct Order {
                std::atomic<int> n{0};
                int big = 0, read = 0;
            };
            const auto order = std::make_shared<Order>();
            Call big_call, read_call;
            const uint64_t big = store.put("big", runs_of(cpu, {3 * server::DiskStore::kChunk}, 11), kSlab, [order, d = big_call.done()](bool ok, const std::string& e) {
                order->big = ++order->n;
                d(ok, e);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            auto back = runs_of(cpu, {kSlab}, 0);
            store.get(small, back, kSlab, [order, d = read_call.done()](bool ok, const std::string& e) {
                order->read = ++order->n;
                d(ok, e);
            });
            const Outcome r = read_call.wait();
            const Outcome b = big_call.wait();
            require(r.ok && b.ok && order->read == 1 && order->big == 2 && bytes_of(back) == small_bytes && in_place(store, big),
                    "a read queued behind a write did not end between its chunks: " + r.error + " " + b.error);
        }
        fs::remove_all(base);
        std::cout << "disk-store: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "disk-store: " << e.what() << '\n';
        return 1;
    }
}
