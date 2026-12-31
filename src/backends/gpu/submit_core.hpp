#pragma once
// GpuBackend's submission engine, bodies of the members the class declares: tickets, waits, work beside the stream, kernel arguments, launch failures, held operations, runs and pacing; backend_core.hpp includes it after the class.

namespace backend {
namespace {

template <class Api>
inline Ticket GpuBackend<Api>::submit() {
    raise_failed();
    pass_.outgrown.clear();   // to the graves under the ticket recorded next, the submission's last
    const Ticket t = record();
    pass_.used = 0;
    next_upload_ = 0;
    for (Upload& u : uploads_) u.at = nullptr;
    return t;
}

template <class Api>
inline Ticket GpuBackend<Api>::record() {
    flush();
    // The event is recorded before the ticket is handed out, so a waiter on another thread never reads a slot not yet recorded for it.
    const Ticket t = tickets_.last() + 1;
    const size_t i = t % kEvents;
    if (t > kEvents) {
        wait(t - kEvents);
        // A thread still in wait() on the slot would synchronise on the ticket recorded next, behind work that may need it (the expert ring's reader), so the slot is closed and its waiters, on an event already done, leave first.
        slot_ticket_[i].store(0, std::memory_order_seq_cst);
        while (syncing_[i].load(std::memory_order_seq_cst)) std::this_thread::yield();
    }
    if (!retired_runs_.empty()) {
        // Ahead of the ticket and with their room made first, so a failed allocation leaves every exec here for the next ticket; the graves keep them until `t` is recorded.
        std::lock_guard<std::mutex> lock(graves_->m);
        graves_->held.reserve(graves_->held.size() + retired_runs_.size());
        for (void* x : retired_runs_) graves_->held.push_back({t, x, Grave::run, 0});
        retired_runs_.clear();
    }
    if (!started_) start();
    fold(t);
    Api::check(Api::event_record(events_[i], stream_), "event_record");
    packets_ += 2;   // with its start
    beside_slot_[i] = false;
    ring_seq_[i].store(host_ring_->last, std::memory_order_relaxed);
    slot_ticket_[i].store(t, std::memory_order_release);
    tickets_.take();
    compute_last_ = t;
    graves_->recorded();
    opened_ = started_ = asked_ = waited_ = wide_ = ids_ = rows_ = work_ahead_ = false;
    for (Ring* r : {&args_, &stage_}) r->tag(t);
    return t;
}

template <class Api>
inline bool GpuBackend<Api>::add_busy(Ticket t, double& sum) {
    if (beside_slot_[t % kEvents]) return true;
    float ms = 0;
    const typename Api::Event from = chained_[t % kEvents] ? events_[(t - 1) % kEvents] : starts_[t % kEvents];
    if (Api::event_elapsed(&ms, from, events_[t % kEvents]) != Api::kSuccess) return false;
    sum += ms;
    return true;
}

template <class Api>
inline void GpuBackend<Api>::fold(Ticket t) {
    if (!reading_ || t < kEvents || t - kEvents + 1 <= read_ || beside_slot_[(t + 1) % kEvents]) return;
    wait(t - kEvents + 1);
    add_busy(t - kEvents + 1, folded_ms_);
}

template <class Api>
inline void GpuBackend<Api>::start() {
    const Ticket t = tickets_.last() + 1;
    chained_[t % kEvents] = !waited_ && t > 1 && !beside_slot_[(t - 1) % kEvents] && !tickets_.settled(t - 1) && !syncing_[(t - 1) % kEvents].load(std::memory_order_acquire) &&
                            Api::event_query(events_[(t - 1) % kEvents]) == Api::kNotReady;
    if (!chained_[t % kEvents]) Api::check(Api::event_record(starts_[t % kEvents], stream_), "event_record");
}

template <class Api>
inline double GpuBackend<Api>::busy_ms(Ticket a, Ticket b) {
    // Ticket a + 1 may start at ticket a's end event, so a is kept only short of the slot the next submission writes before its ticket shows, and is asked again after the reading (docs/src/backends-gpu.md).
    const auto kept = [&] { const Ticket last = tickets_.last(); return a <= b && b <= last && last - a < kEvents - 1; };
    if (!kept()) return -1.0;
    double sum = 0;
    for (Ticket t = a + 1; t <= b; ++t)
        if (!add_busy(t, sum)) return -1.0;
    return kept() ? sum : -1.0;
}

template <class Api>
inline double GpuBackend<Api>::device_ms() {
    sync();
    const Ticket last = tickets_.last();
    double ms = 0;
    if (reading_) {
        // The recording thread reads here, so no slot is written meanwhile and the whole ring is kept, one ticket more than busy_ms answers for.
        double sum = 0;
        Ticket t = std::max(read_, last >= kEvents ? last - kEvents + 1 : Ticket{0});
        while (t < last && add_busy(t + 1, sum)) ++t;
        ms = folded_ms_ + (t == last ? std::max(0.0, sum) : 0.0);
    }
    reading_ = true;
    read_ = last;
    folded_ms_ = 0;
    return ms;
}

template <class Api>
inline Backend::HostTimes GpuBackend<Api>::host_times() const {
    HostTimes t;
    t.launch_ms = launch_ms_;
    return t;
}

template <class Api>
inline Backend::KernelTimes GpuBackend<Api>::kernel_times() {
    KernelTimes out;
    if (!timing_) return out;
    sync();
    (void)Api::set_device(dev_.index);
    std::map<std::string, double> ms;
    for (size_t i = 0; i < timed_.size(); ++i) {
        float t = 0, gap = 0;
        if (Api::event_elapsed(&t, timed_events_[2 * i], timed_events_[2 * i + 1]) != Api::kSuccess) {
            ++out.unresolved;
            continue;
        }
        ms[std::string(timed_[i].name) + (timed_[i].head ? " head" : "")] += t;
        out.dispatches += timed_[i].kernel;
        if (i && Api::event_elapsed(&gap, timed_events_[2 * i - 1], timed_events_[2 * i]) == Api::kSuccess) out.gaps.push_back(std::max(gap, 0.0f));
    }
    out.kernels.assign(ms.begin(), ms.end());
    out.coarse = Api::early_stamps;
    out.ops = timed_.size();
    out.untimed = untimed_;
    untimed_ = 0;
    timed_.clear();
    return out;
}

// The pause before a wait's next query, zero for a yield: a wait yields for its first kWaitSpin and within a window around the end `expect`, the backend's last wait, predicts, and naps up to kWaitNap elsewhere.
inline std::chrono::microseconds wait_nap(std::chrono::microseconds waited, std::chrono::microseconds expect) {
    using us = std::chrono::microseconds;
    if (waited < us(kWaitSpin)) return us(0);
    const us margin = std::max(us(kWaitMargin), expect / 16);
    if (expect.count() > 0 && waited + margin > expect && waited < expect + margin) return us(0);
    return std::min(us(kWaitNap), waited / 8);
}

template <class Api>
inline void GpuBackend<Api>::wait(Ticket t) noexcept {
    const bool side = is_beside(t);
    if (!side && tickets_.settled(t)) return;
    if (side && t > tickets_.last()) return;
    std::atomic<uint32_t>& held = syncing_[t % kEvents];
    held.fetch_add(1, std::memory_order_seq_cst);
    // A slot holds another ticket only once t retired (record).
    if (slot_ticket_[t % kEvents].load(std::memory_order_seq_cst) != t) {
        held.fetch_sub(1, std::memory_order_acq_rel);
        if (!side) tickets_.retired(t);
        return;
    }
    // A ticket's copies into plain memory end on the host, behind its event (docs/src/backends-gpu.md, Plain host memory).
    const uint64_t seq = ring_seq_[t % kEvents].load(std::memory_order_relaxed);
    const uint64_t main_seq = side ? main_seq_[t % kEvents].load(std::memory_order_relaxed) : 0;
    // Polls the event and never synchronises on it, which spins a host thread for the whole wait (docs/src/backends-gpu.md, Host waits).
    typename Api::Error e;
    const auto start = std::chrono::steady_clock::now();
    LongWaits::Wait waiting(long_waits, "submission", t, start);
    const std::chrono::microseconds expect(wait_us_.load(std::memory_order_relaxed));
    const bool ring = has_ring_.load(std::memory_order_relaxed);
    size_t looks = 0;
    bool slept = false;
    while ((e = Api::event_query(events_[t % kEvents])) == Api::kNotReady) {
        slept = true;
        // The device may wait for the word of a landing or of copies back, which never comes where the engine stopped, so the wait looks at the calls now and then.
        if (ring && ++looks % 1024 == 0) watch_copies();
        const auto now = std::chrono::steady_clock::now();
        waiting.look(now);
        const auto nap = wait_nap(std::chrono::duration_cast<std::chrono::microseconds>(now - start), expect);
        if (nap.count()) core::nap(nap);
        else std::this_thread::yield();
    }
    if (slept) wait_us_.store(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
    held.fetch_sub(1, std::memory_order_acq_rel);
    if (e != Api::kSuccess) remember(e, "a submission");
    (side ? beside_ring_ : host_ring_)->wait(seq);
    // A beside ticket also covers the main ring's jobs queued before its window, such as a write into a slab it fills.
    if (side) host_ring_->wait(main_seq);
    if (!side) tickets_.retired(t);
}

template <class Api>
inline bool GpuBackend<Api>::done(Ticket t) noexcept {
    const bool side = is_beside(t);
    if (!side && tickets_.settled(t)) return true;
    if (side && t > tickets_.last()) return true;
    // A slot submitted over again held an earlier ticket that submit waited for; a slot taken while this reads it only reads as later.
    if (t + kEvents <= tickets_.last()) {
        if (!side) tickets_.retired(t);
        return true;
    }
    // HIP holds an event while a thread synchronises on it and a query of it waits that long, so an event some thread waits on reads as not done.
    if (syncing_[t % kEvents].load(std::memory_order_acquire)) return false;
    const uint64_t seq = ring_seq_[t % kEvents].load(std::memory_order_relaxed);
    const uint64_t main_seq = side ? main_seq_[t % kEvents].load(std::memory_order_relaxed) : 0;
    const typename Api::Error e = Api::event_query(events_[t % kEvents]);
    if (e == Api::kNotReady) return false;
    if (e != Api::kSuccess) remember(e, "a submission");
    if (!(side ? beside_ring_ : host_ring_)->done(seq)) return false;
    if (side && !host_ring_->done(main_seq)) return false;
    if (!side) tickets_.retired(t);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::sync() noexcept {
    if (opened_ || graves_->unrecorded()) {
        flush_quiet();
        try { record(); } catch (const std::exception&) {}
    }
    wait(compute_last_);
    wait(beside_last_);
    host_ring_->drain();
    beside_ring_->drain();
    if (ring_) ring_->drain();
}

template <class Api>
inline void GpuBackend<Api>::begin_beside() {
    if (beside_open_) return;
    flush();
    Api::check(Api::set_device(dev_.index), "set_device");
    if (!host_stream_) Api::check(Api::stream_create(&host_stream_), "stream_create");
    if (!fork_) {
        Api::check(Api::event_create(&fork_, true), "event_create");
        std::lock_guard<std::mutex> lock(graves_->m);
        graves_->beside = host_stream_;
    }
    Api::check(Api::event_record(fork_, stream_), "event_record");
    Api::check(Api::stream_wait_event(host_stream_, fork_), "stream_wait_event");
    beside_open_ = true;
    beside_opened_ = opened_;
    beside_asked_ = asked_;
    beside_main_seq_ = host_ring_->last;
}

template <class Api>
inline Ticket GpuBackend<Api>::submit_beside() {
    if (!beside_open_) return submit();
    raise_failed();
    flush();
    beside_open_ = false;
    opened_ = beside_opened_;
    asked_ = beside_asked_;
    const Ticket t = tickets_.last() + 1;
    const size_t i = t % kEvents;
    if (t > kEvents) {
        wait(t - kEvents);
        slot_ticket_[i].store(0, std::memory_order_seq_cst);
        while (syncing_[i].load(std::memory_order_seq_cst)) std::this_thread::yield();
    }
    fold(t);
    Api::check(Api::event_record(events_[i], host_stream_), "event_record");
    beside_slot_[i] = true;
    ring_seq_[i].store(beside_ring_->last, std::memory_order_relaxed);
    main_seq_[i].store(beside_main_seq_, std::memory_order_relaxed);
    slot_ticket_[i].store(t, std::memory_order_release);
    tickets_.take();
    beside_last_ = t;
    graves_->recorded();
    // A main submission started before the window took this ticket's start event, so it starts again under the next one.
    if (started_) start();
    return t;
}

template <class Api>
inline void GpuBackend<Api>::wait_device(Ticket t) {
    if (!is_beside(t) || done(t)) return;
    hold_wait_event(events_[t % kEvents]);
    // Its copies into plain memory end on the beside ring's threads, which the main ring's next jobs wait for.
    host_ring_->after = std::max(host_ring_->after, ring_seq_[t % kEvents].load(std::memory_order_relaxed));
}

template <class Api>
inline void GpuBackend<Api>::raise(Ticket t) {
    (void)t;
    raise_copies();
}

template <class Api>
inline const void* GpuBackend<Api>::arg(const void* src, size_t bytes) {
    // Wider than a slot: read from device memory, which pass_arg fills from the staging ring.
    if (bytes > kArgBytes) return pass_arg(src, bytes);
    void* p = args_.take(*this, std::max<size_t>(bytes, 1));
    std::memcpy(p, src, bytes);
    return p;
}

template <class Api>
inline const void* GpuBackend<Api>::pass_arg(const void* src, size_t bytes) {
    bytes = std::max<size_t>(bytes, 1);
    for (const Upload& u : uploads_)
        if (u.at && u.bytes.size() == bytes && !std::memcmp(u.bytes.data(), src, bytes)) return u.at;
    const size_t take = (bytes + 255) & ~size_t(255);
    if (pass_.used + take > pass_.buffer->size()) {
        // A larger block, its start unused, so the values this submission took before stay where its launches read them, in the old block until the submission ends.
        const size_t grown = std::max(2 * pass_.buffer->size(), size_add(pass_.used, take));
        pass_.outgrown.push_back(std::move(pass_.buffer));
        pass_.buffer = alloc(grown, Memory::device);
        // The new block's zero fill goes with the pass copies, which a flush under runs issues first, so it cannot land after the copies into it.
        if (!ops_.empty() && ops_.back().kind == Held::fill && ops_.back().dst == as_gpu<Api>(*pass_.buffer).data()) ops_.back().pass = true;
    }
    uint8_t* const at = (uint8_t*)as_gpu<Api>(*pass_.buffer).data() + pass_.used;
    pass_.used += take;
    // A set wider than an argument slot goes through the staging ring, a slot of it at a time; a wrap of either ring records a ticket, which leaves the pass values in place.
    const bool wide = bytes > kArgBytes;
    Ring& from = wide ? stage_ : args_;
    const size_t slot = wide ? kStageBytes : kArgBytes;
    for (size_t done = 0; done < bytes; done += slot) {
        const size_t n = std::min(bytes - done, slot);
        uint8_t* const d = at + done;
        void* const h = from.take(*this, n);
        std::memcpy(h, (const uint8_t*)src + done, n);
        // Sets taken end to end in a ring and in the block since the last flush go by one copy, which grows over each, rather than a copy a set; a set that starts a ring slot starts a copy, as CUDA refuses one copy over two pinned blocks.
        if (pass_.copy < ops_.size() && !from.starts_slot(h) && (const uint8_t*)ops_[pass_.copy].src + pass_.copied == h && (uint8_t*)ops_[pass_.copy].dst + pass_.copied == d) {
            ops_[pass_.copy].bytes = pass_.copied + n;
            pass_.copied += (n + 255) & ~size_t(255);
        } else {
            hold_copy(d, h, n, Api::kToDevice, "upload", HostEnd::src);
            const bool held = !ops_.empty() && ops_.back().kind == Held::copy && ops_.back().dst == d;
            if (held) ops_.back().pass = true;
            pass_.copy = held ? ops_.size() - 1 : SIZE_MAX;
            pass_.copied = (n + 255) & ~size_t(255);
        }
    }
    Upload& u = uploads_[next_upload_++ % kUploads];
    u.bytes.assign((const uint8_t*)src, (const uint8_t*)src + bytes);
    u.at = at;
    return at;
}

template <class Api>
inline void GpuBackend<Api>::launch_check(typename Api::Error e, const char* what) {
    Api::check(e, what);
    opened_ = true;
}

template <class Api>
inline void GpuBackend<Api>::latch(typename Api::Error e, const char* where) noexcept {
    if (host_ring_) host_ring_->abandon(), beside_ring_->abandon();
    std::lock_guard<std::mutex> lk(failed_mu_);
    if (!failed_.empty()) return;
    try {
        failed_ = Api::prefix + where + " failed on the device with " + Api::error_name(e);
    } catch (const std::bad_alloc&) {
        failed_ = "device failed";   // short enough to need no memory
    }
}

template <class Api>
inline void GpuBackend<Api>::remember(typename Api::Error e, const char* where) noexcept {
    latch(e, where);
    for (Copies* c : {&land_, &back_}) {
        const std::lock_guard<std::mutex> lock(c->m);
        fail_copies(*c, true);
    }
}

template <class Api>
inline void GpuBackend<Api>::fail_copies(Copies& c, bool running) noexcept {
    for (Landing& l : c.calls) {
        bool ended = l.whole;
        if constexpr (Api::lands) ended = ended && c.ring.done(l.copies) && !c.ring.failed();
        c.lost = c.lost || !ended;
        if (running && !ended)
            for (const auto& b : l.on)
                if (auto held = b.lock()) c.stranded.push_back(std::move(held));
        // A copy still running may give its word meanwhile, which its owner may have seen and which therefore stays.
        // So does a later value its owner put there.
        uint64_t had = !l.word || ended ? l.value : host_load(l.word);
        while ((had & ~kLandFailed) < l.value && !host_replace(l.word, had, l.value | kLandFailed)) {}
        // A call whose copies may still run keeps its value slot and signals, which the ring's end waits for.
        if constexpr (Api::lands) {
            if (!running || ended) c.ring.give(l.copies);
            if (l.behind) c.ring.piece_ended(*l.behind, l.bytes, ended);
        }
        c.stranded.push_back(std::move(l.words));
    }
    c.calls.clear();
    if constexpr (Api::lands) {
        c.ring.leave_all(true);
        c.ring.leave([&c](auto& on) {
            for (auto& held : on) c.stranded.push_back(std::move(held));
            on.clear();
        });
    }
}

template <class Api>
inline const char* GpuBackend<Api>::sweep_copies(Copies& c, std::vector<Landing>& gone) {
    if constexpr (!Api::lands) return nullptr;
    else {
        bool moved = false;
        for (Landing& o : c.calls) {
            const size_t left = c.ring.left(o.copies);
            moved = moved || left != o.left;
            o.left = left;
        }
        // Asked after the counts, so that a call with none left ended well where this says no.
        const bool failed = c.ring.failed();
        const auto stays = [failed](const Landing& o) { return !o.whole || failed || o.left; };
        bool room = true;
        try {
            // A call that ended may be the last piece of a queued copy, which then leaves too.
            gone.reserve(2 * (size_t)std::count_if(c.calls.begin(), c.calls.end(), std::not_fn(stays)) + c.ring.ending());
        } catch (const std::bad_alloc&) {
            // Nothing leaves before there is room for all that may, so the next look takes what ended.
            room = false;
        }
        const auto came = std::partition(c.calls.begin(), c.calls.end(), [&](Landing& o) {
            // The engine stores a word before it counts that copy on the signal, so a word that came is free for the next call while its slot and signal wait for the count.
            if (!failed && o.there()) o.word = nullptr;
            return !room || stays(o);
        });
        if (moved || came != c.calls.end()) c.go_on(), c.ends.fetch_add(1);
        gone.assign(std::make_move_iterator(came), std::make_move_iterator(c.calls.end())), c.calls.erase(came, c.calls.end());
        for (const Landing& o : gone) {
            c.ring.give(o.copies);
            if (o.behind) c.ring.piece_ended(*o.behind, o.bytes, true);
        }
        if (room) c.ring.leave([&gone](auto& on) { gone.emplace_back().kept = std::move(on); });
        const auto still = c.calls.empty() ? std::chrono::steady_clock::duration() : std::chrono::steady_clock::now() - c.moved;
        c.asks = still > std::chrono::seconds(1);
        if (failed) return "a copy beside the device's work";
        if (c.calls.empty()) return nullptr;
        if (c.ran > kLandLimit) return "a copy beside the device's work, which did not end while the device ran other copies for 10 s,";
        if (still > CopyRing<Api>::silent_limit) return "a copy beside the device's work, which did not end within the longest wait for a stopped device,";
        return nullptr;
    }
}

template <class Api>
inline void GpuBackend<Api>::watch_copies() noexcept {
    const char* why = nullptr;
    bool silent = false;
    const uint64_t ended = land_.ends + back_.ends;
    for (Copies* c : {&land_, &back_}) {
        const Copies& other = c == &land_ ? back_ : land_;
        std::vector<Landing> gone;
        const std::lock_guard<std::mutex> lock(c->m);
        c->show(other.ends);
        if (const char* const stop = sweep_copies(*c, gone)) {
            why = stop;
            continue;
        }
        if (c == &land_) send_behind();
        if (other.asks) send_witness(*c);
        silent = silent || (!c->calls.empty() && std::chrono::steady_clock::now() - c->shown > CopyRing<Api>::kSilentNote);
    }
    // Latched before a word says so, and outside the calls' locks, as remember() takes them.
    if (why) return remember(Api::kNotReady, why);
    if (!silent || noted_stop_.exchange(ended) == ended) return;
    try {
        core::note("%sno copy beside the device's work has ended for %lld s: the driver keeps the device's queues stopped, or what copies there hangs; it is waited for up to %lld s", Api::prefix.c_str(), (long long)CopyRing<Api>::kSilentNote.count(), (long long)CopyRing<Api>::silent_limit.count());
    } catch (const std::bad_alloc&) {
        // The line is lost, not the wait.
    }
}

template <class Api>
inline void GpuBackend<Api>::wait_copies(Copies& c, bool all) noexcept {
    // Calls another thread makes meanwhile are not waited for.
    uint64_t last = 0;
    {
        const std::lock_guard<std::mutex> lock(c.m);
        last = c.made;
    }
    core::poll([&] {
        watch_copies();
        const std::lock_guard<std::mutex> lock(c.m);
        return std::none_of(c.calls.begin(), c.calls.end(), [last, all](const Landing& l) { return all || (!l.witness && l.call <= last); });
    });
}

template <class Api>
inline void GpuBackend<Api>::wait_landings() noexcept {
    wait_copies(land_);
}

template <class Api>
inline void GpuBackend<Api>::raise_results() {
    raise_copies();
    ExpertRing::raise(ring_, *this, Api::prefix);
}

// What failed on the device itself; the expert ring's fault stays for whoever records (Backend::faults).
template <class Api>
inline void GpuBackend<Api>::raise_copies() {
    // A kernel ran on a landing's word before the engine counted its copies, one of which may have failed.
    core::poll([&] {
        watch_copies();
        std::lock_guard<std::mutex> lock(land_.m);
        return std::none_of(land_.calls.begin(), land_.calls.end(), [](const Landing& l) { return !l.behind && !l.witness && l.there(); });
    });
    raise_failed();
}

// Every refusal comes before the first copy, so the caller goes on without one; the mutex keeps a call apart from the backend's end and from a failure another thread reports.
template <class Api>
inline bool GpuBackend<Api>::land(const Piece* pieces, size_t n, Ticket after, Buffer& words, size_t word_off, uint64_t value) {
    if constexpr (Api::lands)
        if (land_.ring) return land_on(pieces, n, after, words, word_off, value);
    return lands_[(size_t)no_ring()].fetch_add(1, std::memory_order_relaxed), false;
}

template <class Api>
inline typename GpuBackend<Api>::Land GpuBackend<Api>::parts_of(const Piece* pieces, size_t n, Ticket after, const GpuBuffer<Api>* words, std::vector<Behind::Part>& parts, std::vector<std::shared_ptr<const void>>& on) {
    if (Api::set_device(dev_.index) != Api::kSuccess) return Land::closed;
    // The bytes a kernel left in the device's cache can be written back over a copy's until its submission is done.
    if (after > tickets_.last() || !done(after)) return Land::after;
    parts.reserve(n), on.reserve(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const Piece& p = pieces[i];
        const auto* const d = dynamic_cast<const GpuBuffer<Api>*>(p.dst);
        if (!d || !d->of(graves_) || !p.hold || !d->bare() || !p.bytes || p.dst_off > d->size() || p.bytes > d->size() - p.dst_off) return Land::piece;
        const bool runs = p.runs() > 1;
        if ((p.run && p.bytes % p.run) || (runs && !land_.ring.takes_rows(p.run, p.pitch, p.runs()))) return Land::piece;
        // A copy reads a registration, or `words`, at the address the device sees it by.
        const size_t in = words ? size_t((uintptr_t)p.from - (uintptr_t)words->data()) : 0, span = p.span();
        void* const at = words && in <= words->size() && span <= words->size() - in ? (uint8_t*)words->device_ptr() + in : host_address<Api>(p.from, span, true);
        std::shared_ptr<const void> held = d->weak_from_this().lock();
        if (!at || !held) return Land::piece;
        parts.push_back({(uint8_t*)d->data() + p.dst_off, at, p.bytes, runs ? p.run : 0, runs ? p.pitch : 0});
        on.push_back(std::move(held)), on.push_back(p.hold);
    }
    return Land::landed;
}

template <class Api>
inline void GpuBackend<Api>::room_to_strand(Copies& c, size_t more) {
    size_t touched = more + c.ring.touched();
    for (const Landing& o : c.calls) touched += o.on.size() + 1;
    c.stranded.reserve(c.stranded.size() + touched);
}

template <class Api>
inline void GpuBackend<Api>::send_witness(Copies& c) noexcept {
    if constexpr (Api::lands) try {
        if (!c.ring || c.closed || c.moving || !c.calls.empty() || c.ring.full() || device_failed()) return;
        c.calls.reserve(1), room_to_strand(c, 1);
        Landing l;
        l.witness = true;
        if (Api::set_device(dev_.index) != Api::kSuccess || !c.ring.take(l.copies, 1)) return;
        if (c.ring.witness(l.copies) != Api::kSuccess) return c.ring.skip(l.copies), c.ring.give(l.copies);
        took(c, std::move(l), true);
    } catch (const std::bad_alloc&) {
        // Nothing was issued, so a later look does.
    }
}

template <class Api>
inline bool GpuBackend<Api>::land_on(const Piece* pieces, size_t n, Ticket after, Buffer& words, size_t word_off, uint64_t value) {
    const auto no = [this](Land k) { return lands_[(size_t)k].fetch_add(1, std::memory_order_relaxed), false; };
    const auto* const w = dynamic_cast<const GpuBuffer<Api>*>(&words);
    if (!n || value >= kLandFailed || !w || !w->of(graves_) || !w->coherent() || word_off % sizeof(uint64_t) || words.size() < sizeof(uint64_t) || word_off > words.size() - sizeof(uint64_t)) return no(Land::call);
    Landing l;
    l.word = (uint64_t*)((uint8_t*)w->data() + word_off), l.value = value, l.words = w->weak_from_this().lock();
    if (!l.words) return no(Land::call);
    std::vector<Behind::Part> parts;
    std::vector<std::shared_ptr<const void>> on;
    if (const Land why = parts_of(pieces, n, after, w, parts, on); why != Land::landed) return no(why);
    l.on.assign(on.begin(), on.end());
    std::vector<Landing> gone;
    std::unique_lock<std::mutex> lock(land_.m);
    // A failure seen here is latched by the next look without the lock (watch_copies).
    if (land_.closed || device_failed() || sweep_copies(land_, gone)) return no(Land::closed);
    if (land_.moving) return no(Land::moving);
    // A word another call has yet to give would take that call's failure for this one's.
    if (std::any_of(land_.calls.begin(), land_.calls.end(), [&](const Landing& o) { return o.word == l.word; })) return no(Land::word);
    // A value not above the word's would read as there, to an equal look or a wait for at least it, before any copy ended.
    if (host_load(l.word) >= value) return no(Land::value);
    // Nothing allocates once a copy runs, neither here nor where a failure strands what the calls under way touch.
    land_.calls.reserve(land_.calls.size() + 1), room_to_strand(land_, l.on.size() + 1);
    size_t whole = 0, rows = 0;
    for (const Behind::Part& p : parts) p.run ? rows += land_.ring.row_copies(p.run, p.pitch, p.bytes / p.run) : ++whole;
    if (!land_.ring.take(l.copies, whole + 1, rows)) return no(Land::room);
    typename Api::Error e = Api::kSuccess;
    size_t out = 0;
    // Every copy names the signal, so ROCr ends each with its completion write and the ring runs the next only after it (docs/ROCM.md, Streams).
    for (; out < n && e == Api::kSuccess; ++out) e = land_.ring.copy(l.copies, parts[out], 0, parts[out].bytes);
    if (e != Api::kSuccess && !l.copies.issued && !l.copies.rows_issued) return land_.ring.skip(l.copies), land_.ring.give(l.copies), no(Land::copy);
    // The word lands after the pieces' bytes, in the ring's order.
    if (e == Api::kSuccess) e = land_.ring.word(l.copies, (uint8_t*)w->device_ptr() + word_off, value);
    if (e != Api::kSuccess) land_.ring.skip(l.copies);
    took(land_, std::move(l), e == Api::kSuccess);
    if (land_.ring.shared()) lands_[(size_t)Land::engine_shared].fetch_add(1, std::memory_order_relaxed);
    if (land_.ring.by_kernel()) lands_[(size_t)Land::by_kernel].fetch_add(1, std::memory_order_relaxed);
    if (e == Api::kSuccess) return lands_[(size_t)Land::landed].fetch_add(1, std::memory_order_relaxed), send_behind(), true;
    lands_[(size_t)Land::failed].fetch_add(1, std::memory_order_relaxed);
    // The failure is the backend's before any word says so, latched outside the lock since the rings' locks it takes are held where remember() takes this one.
    lock.unlock();
    latch(e, "a copy beside the device's work");
    lock.lock();
    // The word says so only once no copy runs, or what the copies touch is kept.
    fail_copies(land_, !land_.ring.ended(std::chrono::seconds(1)));
    return true;
}

template <class Api>
inline void GpuBackend<Api>::send_behind() noexcept {
    bool set = false;
    if constexpr (Api::lands) try {
        while (!land_.closed && !land_.moving) {
            const bool waited = std::any_of(land_.calls.begin(), land_.calls.end(), [](const Landing& o) { return !o.behind && !o.witness; });
            Landing l;
            l.behind = land_.ring.next(waited);
            // With no slot free it stays queued, for the look after a call has ended.
            if (!l.behind || land_.ring.full()) break;
            land_.calls.reserve(land_.calls.size() + 1), room_to_strand(land_, 1);
            set = set || Api::set_device(dev_.index) == Api::kSuccess;
            if (!set || !land_.ring.take_next(l.copies, *l.behind)) {
                l.behind->cut = true;
                break;
            }
            l.bytes = land_.ring.send(l.copies, *l.behind);
            if (!l.bytes) {
                if (land_.ring.refused_part_way(l.copies, *l.behind)) took(land_, std::move(l), true);
                else land_.ring.give(l.copies);
                continue;
            }
            took(land_, std::move(l), true);
            lands_[(size_t)Land::behind].fetch_add(1, std::memory_order_relaxed);
            if (land_.ring.by_kernel()) lands_[(size_t)Land::by_kernel].fetch_add(1, std::memory_order_relaxed);
        }
    } catch (const std::bad_alloc&) {
        // Nothing of this piece was issued, so it goes at a later turn.
    }
}

template <class Api>
template <class Change>
inline bool GpuBackend<Api>::turn_behind(const Change& change, const Behind* b, BehindAt* at) {
    const char* failed = nullptr;
    bool left = false;
    if constexpr (Api::lands) {
        // Only a look at both directions finds a dead engine before the longest wait, and the ring's reader has no other.
        if (land_.asks) watch_copies();
        std::vector<Landing> gone;
        const std::lock_guard<std::mutex> lock(land_.m);
        change();
        failed = sweep_copies(land_, gone);
        if (!failed) send_behind();
        left = land_.ring.any();
        if (b) *at = b->look();
    }
    if (!failed) return left;
    remember(Api::kNotReady, failed);
    if (b) {
        const std::lock_guard<std::mutex> lock(land_.m);
        *at = b->look();
    }
    return false;
}

template <class Api>
inline Backend::BehindPtr GpuBackend<Api>::copy_behind(const Piece* pieces, size_t n, Ticket after, bool needed) {
    const auto no = [this](Land k) { return lands_[(size_t)k].fetch_add(1, std::memory_order_relaxed), nullptr; };
    if constexpr (!Api::lands) return no(Land::unsupported);
    else {
        if (!land_.ring) return no(no_ring());
        if (!n) return no(Land::call);
        auto b = std::make_shared<Behind>();
        if (const Land why = parts_of(pieces, n, after, nullptr, b->parts, b->on); why != Land::landed) return no(why);
        for (const auto& p : b->parts) b->bytes += p.bytes;
        b->needed = needed;
        bool taken = false;
        (void)turn_behind([&] {
            if (land_.closed || device_failed()) return;
            room_to_strand(land_, b->on.size());
            land_.ring.queue(b), taken = true;
        });
        return taken ? b : no(Land::closed);
    }
}

template <class Api>
inline void GpuBackend<Api>::copy_needed(const BehindPtr& b) {
    if constexpr (Api::lands) (void)turn_behind([&] { land_.ring.need(b); });
}

template <class Api>
inline void GpuBackend<Api>::copy_cut(const BehindPtr& b) {
    if constexpr (Api::lands)
        if (b) (void)turn_behind([&] { b->cut = true; });
}

template <class Api>
inline Backend::BehindAt GpuBackend<Api>::copy_at(const BehindPtr& b) {
    BehindAt at;
    if constexpr (Api::lands) (void)turn_behind([] {}, b.get(), &at);
    return at;
}

template <class Api>
inline bool GpuBackend<Api>::copies_go_on() {
    return turn_behind([] {});
}

template <class Api>
inline bool GpuBackend<Api>::device_failed() noexcept {
    std::lock_guard<std::mutex> lk(failed_mu_);
    return !failed_.empty();
}

template <class Api>
inline void GpuBackend<Api>::raise_failed() {
    {
        std::lock_guard<std::mutex> lk(failed_mu_);
        if (!failed_.empty()) throw std::runtime_error(failed_);
    }
    if (host_load(fault_)) {
        if (host_ring_) host_ring_->abandon(), beside_ring_->abandon();
        std::lock_guard<std::mutex> lk(failed_mu_);
        if (failed_.empty())
            failed_ = Api::prefix + "a grid barrier on " + ordinal() + " waited past its deadline with its blocks never all resident; another process may share the device's compute units";
        throw std::runtime_error(failed_);
    }
}

template <class Api>
inline void GpuBackend<Api>::hold(const Held& op) {
    materialize();
    if (op.kind == Held::kernel && op.rule) ++row_launches_[op.rule - 1][op.slot];
    ops_.push_back(op);
    opened_ = true;
    // A whole sum the collective held stays held with the work around it, which the group's flush issues on every member together (held_sums).
    if (flush_held_) {
        flush_held_ = false;
        if (whole_due()) return flush();
    }
    // A device with nothing left running starts on the first few, rather than waiting while the host records a whole chunk; it is asked once a submission, at the first few, so a short one asks nothing.
    // Under graph runs every decode submission flushes at the first few, so a pass's runs are cut alike; between the members' launches of one held sum nothing flushes (docs/src/backends-gpu.md, Held sums).
    if (in_sum_) return;
    if (ops_.size() >= kFirstChunk && !asked_) {
        asked_ = true;
        if (runs_on() || done(compute_last_)) return flush_chunk();
    }
    if (ops_.size() >= dev_.profile.dispatch_chunk) flush_chunk();
}

template <class Api>
inline void GpuBackend<Api>::flush_chunk() {
    const bool was = keep_slot_;
    keep_slot_ = true;
    try {
        flush();
    } catch (...) {
        keep_slot_ = was;
        throw;
    }
    keep_slot_ = was;
}

template <class Api>
inline void GpuBackend<Api>::issue(typename Api::Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, const Args& args, const char* name, unsigned shared, bool alone,
                                     std::pair<gpu_plan::RuleId, uint8_t> rule) {
    // A held inject goes first, since its hold may flush and empty op_bytes_ under an offset taken before it.
    materialize();
    const size_t at = (op_bytes_.size() + 15) & ~size_t(15);
    size_t size = args.size, slots_at = 0;
    void* slots[gpu_shape::kSeenSlots];
    if constexpr (Api::seen_args)
        if (args.named) {
            // The slots follow the arguments at a pointer's alignment, as Args::put would lay them out, with the gap left zero by the resize.
            slots_at = (args.size + 7) & ~size_t(7);
            size = slots_at + sizeof slots;
            if (size > Args::kBytes) throw std::logic_error("gpu: kernel arguments past their buffer");
            graves_->seen.name(args.bytes, args.size, slots, gpu_shape::kSeenSlots);
        }
    op_bytes_.resize(at + size);
    std::memcpy(op_bytes_.data() + at, args.bytes, args.size);
    if (slots_at) std::memcpy(op_bytes_.data() + at + slots_at, slots, sizeof slots);
    hold({Held::kernel, f, gx, gy, gz, threads, name, at, size, nullptr, nullptr, shared, Api::kAnyCopy, head_, alone, false, rule.first, rule.second});
}

template <class Api>
inline void GpuBackend<Api>::open_slot(bool to_plain) {
    // A pending take launches first, so a launch that throws leaves no slot open without its wait.
    materialize();
    HostRing<Api>& r = ring();
    const size_t k = r.next;
    r.next = (r.next + 1) % kRingSlots;
    const uint64_t use = ++r.uses[k];
    r.job = {};
    r.job.kind = to_plain ? HostJob::to_plain : HostJob::from_plain;
    r.job.slot = k;
    r.job.use = use;
    r.open = true;
    r.used = 0;
    hold_wait(to_plain ? r.free_word(k) : r.ready_word(k), to_plain ? use - 1 : use);
}

template <class Api>
inline void GpuBackend<Api>::close_slot() {
    HostRing<Api>& r = ring();
    if (!r.open) return;
    // A pending take launches first, so the write below is held once the job is queued (a refused flush settles it, settle_ring).
    materialize();
    // The launch may have flushed, which closed the slot.
    if (!r.open) return;
    r.open = false;
    const bool to_plain = r.job.kind == HostJob::to_plain;
    const size_t k = r.job.slot;
    const uint64_t use = r.job.use;
    r.last = r.push(std::move(r.job));
    hold_write(to_plain ? r.ready_word(k) : r.free_word(k), use);
}

template <class Api>
inline void GpuBackend<Api>::ring_copy(bool to_plain, const GpuBuffer<Api>& plain, size_t plain_off, uint8_t* device, size_t bytes) {
    HostRing<Api>& r = ring();
    r.check();
    if (!r.made()) Api::check(Api::set_device(dev_.index), "set_device"), r.ready();
    const HostJob::Kind kind = to_plain ? HostJob::to_plain : HostJob::from_plain;
    for (size_t done = 0; done < bytes;) {
        if (r.open && (r.job.kind != kind || r.used == kHostSlotBytes)) close_slot();
        // A hold may flush, and a flush may close the slot, so the slot is checked again after its wait and the piece joins the job before its copy is held.
        if (!r.open) {
            open_slot(to_plain);
            continue;
        }
        const size_t m = std::min(bytes - done, kHostSlotBytes - r.used);
        uint8_t* const at = r.slot(r.job.slot) + r.used;
        r.job.pieces.push_back({plain.plain_memory(), plain_off + done, r.used, m});
        r.used += m;
        if (to_plain) hold_copy(at, device + done, m, Api::kAnyCopy, "readback", HostEnd::dst);
        else hold_copy(device + done, at, m, Api::kAnyCopy, "upload", HostEnd::src);
        done += m;
    }
}

template <class Api>
inline void GpuBackend<Api>::settle_ring(const std::vector<Held>& ops, size_t from) noexcept {
    HostRing<Api>& r = ring();
    const typename Api::Stream s = beside_open_ ? host_stream_ : stream_;
    try {
        for (size_t k = from; k < ops.size(); ++k)
            if (ops[k].kind == Held::write_word) settle_word(r, s, ops[k].dst, ops[k].bytes);
        if (r.open) {
            r.open = false;
            const bool to_plain = r.job.kind == HostJob::to_plain;
            const size_t k = r.job.slot;
            const uint64_t use = r.job.use;
            r.last = r.push(std::move(r.job));
            settle_word(r, s, to_plain ? r.ready_word(k) : r.free_word(k), use);
        }
    } catch (...) {
        host_ring_->abandon();
        beside_ring_->abandon();
    }
}

template <class Api>
inline void GpuBackend<Api>::settle_word(HostRing<Api>& r, typename Api::Stream s, void* word, uint64_t use) {
    size_t k;
    bool ready;
    if (!r.slot_of(word, k, ready)) return;
    if (!ready) Api::check(Api::wait_word(s, r.ready_word(k), use), "wait_word");
    Api::check(Api::write_word(s, word, use), "write_word");
}

template <class Api>
inline void GpuBackend<Api>::flush() {
    // A slot towards the device closes at every flush, since the device waits for its fill.
    if (host_ring_ && (!keep_slot_ || ring().job.kind == HostJob::from_plain)) close_slot();
    if (!group_ || group_flush_ || !held_sums()) return flush_own();
    // No free runs until every member's part is on its stream (sum_fence).
    const GroupFlush<Api> fence(*group_, true);
    // A member whose launch throws leaves its peers' held sums to go out anyway, so they do not wait for a launch the host keeps.
    const bool group_asked = asked_;
    std::exception_ptr failed;
    if (!Api::build_runs_first) {
        for (GpuBackend<Api>* b : *group_) {
            if (group_asked && !b->ops_.empty()) b->asked_ = true;
            try {
                b->flush_own(b == this);
            } catch (...) {
                if (!failed) failed = std::current_exception();
            }
        }
        if (failed) std::rethrow_exception(failed);
        return;
    }
    // Every member builds its runs before any member launches: such a build waits for its device's stream, which a launched part of the sum holds until its peers' parts launch.
    std::vector<char> ready(group_->size(), 0);
    for (size_t m = 0; m < group_->size(); ++m) {
        GpuBackend<Api>* b = (*group_)[m];
        if (group_asked && !b->ops_.empty()) b->asked_ = true;
        try {
            b->ready_own(b == this);
            ready[m] = 1;
        } catch (...) {
            if (!failed) failed = std::current_exception();
        }
    }
    for (size_t m = 0; m < group_->size(); ++m) {
        try {
            if (ready[m]) (*group_)[m]->launch_own();
        } catch (...) {
            if (!failed) failed = std::current_exception();
        }
    }
    if (failed) std::rethrow_exception(failed);
}

template <class Api>
inline void GpuBackend<Api>::flush_quiet() noexcept {
    try {
        flush();
    } catch (...) {
        // A held sum's launch lost here cancelled the sum, which its collective tells whoever reads the rows (Collective::gave_up).
    }
}

template <class Api>
inline bool GpuBackend<Api>::held_sums() const {
    for (const GpuBackend<Api>* b : *group_)
        if (b->sum_held_) return true;
    return false;
}

template <class Api>
inline bool GpuBackend<Api>::whole_due() const {
    if (!sum_held_) return true;
    if (!timing_ || group_flush_) return false;
    return std::none_of(group_->begin(), group_->end(), [](const GpuBackend<Api>* b) { return b->pending_ && b->pending_->take && b->pending_->take->whole; });
}

template <class Api>
inline bool GpuBackend<Api>::first_launch(const std::vector<Held>& ops) {
    bool first = false;
    for (const Held& op : ops)
        if (op.kind == Held::kernel) first |= issued_.insert(op.f).second;
    return first;
}

template <class Api>
inline void GpuBackend<Api>::widen(size_t rows) {
    wide_ |= rows > kRunRows;
    rows_ = true;
}

template <class Api>
inline void GpuBackend<Api>::flush_own(bool own) {
    ready_own(own);
    launch_own();
}

template <class Api>
inline void GpuBackend<Api>::ready_own(bool own) {
    if (own || (pending_ && pending_->take && pending_->take->whole)) materialize();
    push_.reset();
    pass_.copy = SIZE_MAX;
    if (Api::build_runs_first) {
        ready_runs_.clear();
        ready_failed_ = nullptr;
    }
    if (!runs_on() || ops_.empty()) return;
    // Pass copies go first, so they do not cut the runs of the kernels around them; those after the sum move it later.
    if (sum_held_) sum_end_ += (size_t)std::count_if(ops_.begin() + (std::ptrdiff_t)std::min(sum_end_, ops_.size()), ops_.end(), [](const Held& o) { return o.pass; });
    std::stable_partition(ops_.begin(), ops_.end(), [](const Held& o) { return o.pass; });
    if constexpr (Api::kRunGraphs) {
        if (!Api::build_runs_first) return;
        try {
            for (size_t i = 0; i < ops_.size(); ++i) {
                const size_t end = run_end(ops_, i);
                if (end - i >= kMinRun) ready_runs_.push_back({i, end, find_run(ops_, i, end, op_bytes_)});
                if (end > i) i = end - 1;
            }
        } catch (...) {
            ready_failed_ = std::current_exception();
        }
    }
}

template <class Api>
inline void GpuBackend<Api>::launch_own() {
    unsigned* const sum = sum_held_ ? sum_status_ : nullptr;
    unsigned* const cancel = sum_held_ ? sum_cancel_ : nullptr;
    const size_t sum_end = sum_held_ ? sum_end_ : 0;
    sum_held_ = false;
    if (ops_.empty()) return;
    std::vector<Held> ops;
    std::vector<uint8_t> bytes;
    ops.swap(ops_);
    bytes.swap(op_bytes_);
    unsigned* const take = take_status_;
    take_status_ = nullptr;
    // The host's time in the launches, also where one throws.
    struct Timed {
        double& ms;
        std::chrono::steady_clock::time_point from;
        ~Timed() { ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(); }
    } timed_launches{launch_ms_, std::chrono::steady_clock::now()};
    // A timing backend's stream waits behind its gate word until the host has issued the whole chunk, so a host behind its device shows as idle before the chunk's first op rather than inside one (docs/src/backends-gpu.md).
    // A chunk holding a kernel's first launch goes out ungated: on gfx1201 the first launch of a kernel that keeps scratch memory never returned while its stream waited behind the gate (docs/src/backends-gpu.md).
    uint64_t* const gate = timing_ && !first_launch(ops) ? (uint64_t*)as_gpu<Api>(*gate_).data() : nullptr;
    // Where an event recorded behind running work may carry an early time, the flush before this one ends first, so this one's starts are its own; the time the host takes to issue it then shows as idle.
    if (gate && Api::early_stamps && !timed_.empty()) Api::check(Api::event_sync(timed_event(2 * timed_.size() - 1)), "event_sync");
    const bool fenced = gate && !group_flush_;   // a group's flush holds the gate fence for every member (GroupFlush)
    if (fenced) gate_fence().gate_enter();
    size_t i = 0, next_run = 0;
    try {
        if (Api::build_runs_first && ready_failed_) std::rethrow_exception(std::exchange(ready_failed_, nullptr));
        // HIP finds a module's function through the calling thread's device, which another backend's call may have changed; a refusal settles the ring words like a refused launch.
        Api::check(Api::set_device(dev_.index), "set_device");
        follow_share();
        if constexpr (Api::kStreamPackets) pace(true);
        if (gate) {
            if (!started_ && !beside_open_) waited_ = true;
            Api::check(Api::wait_word(stream_, as_gpu<Api>(*gate_).device_ptr(), ++gated_), "wait_word");
        }
        for (; i < ops.size(); ++i) {
            const Held& op = ops[i];
            // A gated stream runs nothing until the chunk is out, so no wait for it comes inside one.
            if constexpr (Api::kStreamPackets) pace(!gate);
            // A submission's busy time starts at its first operation after its waits on other devices (busy_ms).
            const bool peer = op.kind == Held::wait_word || op.kind == Held::wait_peer;
            if (!started_ && !beside_open_ && peer) waited_ = true;
            if (!started_ && !beside_open_ && !peer && op.kind != Held::wait_event) {
                start();
                started_ = true;
            }
            // A timing backend times each kernel, so its kernels launch one at a time.
            if constexpr (Api::kRunGraphs) {
                ReadyRun r{};
                if (run_at(ops, bytes, i, next_run, r)) {
                    packets_ += r.to - r.from;
                    if (r.exec) {
                        const typename Api::Error e = Api::run_launch(r.exec, stream_);
                        // An exec the runtime refused is not kept, so its run builds again instead of failing every later pass.
                        if (e != Api::kSuccess) {
                            const auto run = std::find_if(runs_.begin(), runs_.end(), [&](const Run& x) { return x.exec == r.exec; });
                            if (run != runs_.end()) retire_run(run);
                        }
                        launch_check(e, op.name);
                        ++run_launches_;
                    } else {
                        for (size_t k = r.from; k < r.to; ++k) launch_one(ops[k], bytes);
                    }
                    work_ahead_ = true;
                    i = r.to - 1;
                    continue;
                }
            }
            const bool timed = timing_ && !beside_open_ && op.kind <= Held::fill && timed_.size() < kTimedOps;
            if (timing_ && !beside_open_ && op.kind <= Held::fill && !timed) ++untimed_;
            if (timed) Api::check(Api::event_record(timed_event(2 * timed_.size()), stream_), "event_record");
            if (timed && delay_.count()) std::this_thread::sleep_for(delay_);
            packets_ += (op.kind == Held::kernel ? 1 : kOpPackets) + (timed ? 2 : 0);
            if (op.kind == Held::kernel) {
                launch_one(op, bytes);
            } else if (op.kind == Held::copy) {
                launch_copy(op, beside_open_ ? host_stream_ : stream_);
            } else if (op.kind == Held::wait_word) {
                launch_check(Api::wait_word(beside_open_ ? host_stream_ : stream_, op.dst, op.bytes), op.name);
            } else if (op.kind == Held::write_word) {
                launch_check(Api::write_word(beside_open_ ? host_stream_ : stream_, op.dst, op.bytes), op.name);
            } else if (op.kind == Held::wait_event) {
                launch_check(Api::stream_wait_event(stream_, (typename Api::Event)op.dst), op.name);
            } else if (op.kind == Held::wait_peer) {
                launch_check(Api::stream_wait_event(beside_open_ ? host_stream_ : stream_, (typename Api::Event)op.dst), op.name);
            } else if (op.kind == Held::record) {
                launch_check(Api::event_record((typename Api::Event)op.dst, beside_open_ ? host_stream_ : stream_), op.name);
            } else {
                launch_check(Api::zero_async(op.dst, op.bytes, stream_), op.name);
            }
            if (!beside_open_) work_ahead_ = true;
            if (timed) {
                Api::check(Api::event_record(timed_event(2 * timed_.size() + 1), stream_), "event_record");
                timed_.push_back({op.kind == Held::fill ? "fill" : op.name, op.head, op.kind == Held::kernel});
            }
        }
    } catch (...) {
        if (host_ring_) settle_ring(ops, i);
        if (gate) host_store(gate, gated_);
        if (fenced) gate_fence().gate_leave();
        if (take) host_store(take, kTakeRefused);
        // A failure at or before the held sum's last launch leaves the sum without this member: its launched peers stop waiting now (the cancel word) and the group turns conservative.
        if (sum && i < sum_end) {
            host_store(sum, 1u);
            host_store(cancel, 1u);
        }
        throw;
    }
    if (gate) host_store(gate, gated_);
    if (fenced) gate_fence().gate_leave();
    // The vectors keep their capacity for the next records.
    ops.clear();
    bytes.clear();
    ops_.swap(ops);
    bytes.swap(op_bytes_);
}

template <class Api>
inline void GpuBackend<Api>::pace(bool wait) {
    if (packets_ - packets_marked_ >= kMarkEvery && mark_next_ - mark_first_ < kMarks) {
        typename Api::Event& e = marks_[mark_next_ % kMarks];
        if (!e) Api::check(Api::event_create(&e, false), "event_create");
        Api::check(Api::event_record(e, stream_), "event_record");
        mark_at_[mark_next_++ % kMarks] = packets_marked_ = ++packets_;
    }
    while (wait && packets_ - packets_done_ > Api::kStreamPackets / 2 && mark_first_ != mark_next_) {
        Api::check(Api::event_sync(marks_[mark_first_ % kMarks]), "event_sync");
        packets_done_ = mark_at_[mark_first_++ % kMarks];
    }
}

template <class Api>
inline typename Api::Event GpuBackend<Api>::timed_event(size_t i) {
    while (timed_events_.size() <= i) {
        typename Api::Event e{};
        Api::check(Api::event_create(&e, true), "event_create");
        timed_events_.push_back(e);
    }
    return timed_events_[i];
}

template <class Api>
inline typename Api::Stream GpuBackend<Api>::sum_stream(bool copies) {
    typename Api::Stream& s = copies ? copy_stream_ : beside_stream_;
    if (!s) {
        Api::check(Api::set_device(dev_.index), "set_device");
        open_stream(s);
        if constexpr (Api::lands)
            if (!copies) move_ring(land_), move_ring(back_);
    }
    return s;
}

template <class Api>
inline void GpuBackend<Api>::open_stream(typename Api::Stream& s) {
    Api::check(Api::stream_create(&s), "stream_create");
    typename Api::Event e = nullptr;
    typename Api::Error r = Api::event_create(&e, false);
    if (r == Api::kSuccess) r = Api::event_record(e, s);
    if (r == Api::kSuccess) r = Api::event_sync(e);
    if (e) (void)Api::event_destroy(e);
    Api::check(r, "event_record");
}


template <class Api>
inline size_t GpuBackend<Api>::run_end(const std::vector<Held>& ops, size_t i) {
    if (ops[i].kind != Held::kernel || ops[i].alone) return i;
    size_t end = i + 1;
    while (end < ops.size() && ops[end].kind == Held::kernel && !ops[end].alone) ++end;
    return end;
}

template <class Api>
inline bool GpuBackend<Api>::run_at(const std::vector<Held>& ops, const std::vector<uint8_t>& bytes, size_t i, size_t& next, ReadyRun& r) {
    if (Api::build_runs_first) {
        if (next >= ready_runs_.size() || ready_runs_[next].from != i) return false;
        r = ready_runs_[next++];
        return true;
    }
    if (!runs_on()) return false;
    const size_t end = run_end(ops, i);
    if (end - i < kMinRun) return false;
    r = {i, end, find_run(ops, i, end, bytes)};
    return true;
}

template <class Api>
inline void GpuBackend<Api>::launch_one(const Held& op, std::vector<uint8_t>& bytes) {
    launch_check(Api::launch(op.f, op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, stream_, bytes.data() + op.at, op.size), op.name);
}

template <class Api>
inline void GpuBackend<Api>::launch_copy(const Held& op, typename Api::Stream stream) {
    // Behind unfinished work the runtime holds a copy back on the host and polls until that work ends, so a kernel makes it in the queue's order (docs/src/backends-gpu.md, Copies behind work).
    // The runtime itself makes small copies by a kernel of its own, and a copy on the stream beside stays the engine's, since a kernel there shares the device with the main stream's.
    const bool to_host = HostEnd(op.gx) == HostEnd::dst;
    // Where the runtime starts its own copies ahead of the stream's waits, kernels make every copy, on either stream and at every size.
    if (Api::early_copies && !op.gx) {
        // Ends that overlap go in pieces as long as they lie apart, from the side the bytes move to, so no piece writes what a later one reads.
        const uint8_t* const from = (const uint8_t*)op.src;
        uint8_t* const to = (uint8_t*)op.dst;
        const bool up = to > from;
        const size_t apart = up ? to - from : from - to, piece = apart < op.bytes ? apart : op.bytes;
        for (size_t done = 0; piece && done < op.bytes; done += piece) {
            const size_t n = std::min(piece, op.bytes - done), at = up ? op.bytes - done - n : done;
            count_launch(kCopy);
            const Args args(to + at, from + at, (unsigned long long)n);
            launch_check(Api::launch(kernels_[kCopy], copy_blocks(n), 1, 1, kThreads, 0, stream, (void*)args.bytes, args.size), op.name);
        }
        return;
    }
    const unsigned groups = op.gx && (Api::early_copies || op.bytes > Api::kKernelCopy) ? copy_groups_[to_host] : 0;
    if (groups && (Api::early_copies || (!beside_open_ && behind_work()))) {
        count_launch(kCopyHost);
        // To the host a block takes its share in pieces, from it the blocks take turns a word a lane.
        const size_t turn = size_t(groups) * gpu_shape::kCopyWaveThreads * 16;
        const unsigned steps = to_host ? unsigned(std::min<size_t>((op.bytes + turn - 1) / turn, gpu_shape::kCopyHostSteps)) : 1;
        const Args args((unsigned char*)op.dst, (const unsigned char*)op.src, (unsigned long long)op.bytes, steps, unsigned(Api::early_copies));
        return launch_check(Api::launch(kernels_[kCopyHost], groups, 1, 1, gpu_shape::kCopyWaveThreads, 0, stream, (void*)args.bytes, args.size), op.name);
    }
    launch_check(Api::copy_async(op.dst, op.src, op.bytes, op.dir, stream), "copy_async");
}

template <class Api>
inline void GpuBackend<Api>::retire_run(typename std::list<Run>::iterator run) {
    for (auto [a, b] = run_index_.equal_range(run->hash); a != b; ++a)
        if (a->second == run) {
            run_index_.erase(a);
            break;
        }
    // To the graves at the next ticket: a flush may run under the graves' lock (~GpuBuffer).
    retired_runs_.push_back(run->exec);
    runs_.erase(run);
}

template <class Api>
inline void* GpuBackend<Api>::find_run(const std::vector<Held>& ops, size_t from, size_t to, const std::vector<uint8_t>& bytes) {
    ++run_calls_;
    run_key_.clear();
    auto put = [&](const void* p, size_t n) { run_key_.insert(run_key_.end(), (const uint8_t*)p, (const uint8_t*)p + n); };
    for (size_t i = from; i < to; ++i) {
        const Held& op = ops[i];
        const unsigned head[6] = {op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, (unsigned)op.size};
        put(&op.f, sizeof op.f);
        put(head, sizeof head);
        put(bytes.data() + op.at, op.size);
    }
    // FNV-1a over 64-bit words, then a mix so both halves depend on every word; the key compare below keeps a lookup exact.
    uint64_t h = 1469598103934665603ull;
    size_t k = 0;
    for (; k + 8 <= run_key_.size(); k += 8) {
        uint64_t w;
        std::memcpy(&w, run_key_.data() + k, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    for (; k < run_key_.size(); ++k) h = (h ^ run_key_[k]) * 1099511628211ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    auto it = runs_.end();
    for (auto [a, b] = run_index_.equal_range(h); a != b; ++a)
        if (a->second->key == run_key_) {
            it = a->second;
            break;
        }
    if (it == runs_.end()) {
        // Runs issued one kernel at a time age the execs too, so those a prompt left behind give way to a decode's, which comes back every pass.
        const auto last = run_seen_.find(h);
        const auto before = last == run_seen_.end() ? run_seen_before_.find(h) : run_seen_before_.end();
        const bool seen = last != run_seen_.end() || before != run_seen_before_.end();
        const size_t away = !seen ? 0 : run_calls_ - (last != run_seen_.end() ? last->second : before->second);
        if (last != run_seen_.end()) {
            last->second = run_calls_;
        } else {
            if (run_seen_.size() >= kSeen) {
                run_seen_before_.swap(run_seen_);
                run_seen_.clear();
            }
            run_seen_.emplace(h, run_calls_);
        }
        if (!seen || (runs_.size() >= kRuns && away >= run_calls_ - runs_.back().launched)) return nullptr;
    }
    if (it == runs_.end()) {
        const std::shared_lock<std::shared_mutex> no_destroy(exec_destroy<Api>(), std::try_to_lock);
        if (!no_destroy) {
            fell_back(Fallback::run_build, [&] { return "a run of " + std::to_string(to - from) + " kernels launches them one at a time: another graph exec is being destroyed"; });
            return nullptr;
        }
        std::vector<typename Api::RunNode> nodes;
        for (size_t i = from; i < to; ++i) {
            const Held& op = ops[i];
            nodes.push_back({op.f, op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, bytes.data() + op.at, op.size});
        }
        void* exec = nullptr;
        // A node's function is found through the calling thread's device, which in a group's flush that readies every member first is another member's until this one launches.
        if (Api::build_runs_first) Api::check(Api::set_device(dev_.index), "set_device");
        const typename Api::Error e = Api::run_build(&exec, nodes.data(), nodes.size());
        if (e != Api::kSuccess && exec) retired_runs_.push_back(exec);
        launch_check(e, ops[from].name);
        runs_.push_front({run_key_, h, exec});
        run_index_.emplace(h, runs_.begin());
        ++run_builds_;
        if (runs_.size() > kRuns) retire_run(std::prev(runs_.end()));   // the least recently launched
        it = runs_.begin();
    } else if (it != runs_.begin()) {
        runs_.splice(runs_.begin(), runs_, it);
    }
    it->launched = run_calls_;
    return it->exec;
}

} // namespace
} // namespace backend
