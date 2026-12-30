#pragma once
// The fences that keep a tensor group's timing flushes and held sums apart from runtime calls that wait on a stream.

#include <condition_variable>
#include <mutex>
#include <vector>

namespace backend {
namespace {

template <class Api> class GpuBackend;

// Keeps timing flushes with a closed gate apart from runtime calls that wait on a stream or on every stream of a device, process wide.
// Such a call can hold a runtime lock while it waits behind the gate, and the flushing thread would then block on that lock before it opens the gate (docs/src/backends-gpu.md).
class GateFence {
public:
    void gate_enter() {
        std::unique_lock<std::mutex> lock(m_);
        wake_.wait(lock, [&] { return !waiting_ && !syncing_; });
        ++gated_;
    }
    void gate_leave() {
        std::lock_guard<std::mutex> lock(m_);
        if (!--gated_) wake_.notify_all();
    }
    void sync_enter() {
        std::unique_lock<std::mutex> lock(m_);
        ++waiting_;
        wake_.wait(lock, [&] { return !gated_; });
        --waiting_;
        ++syncing_;
    }
    void sync_leave() {
        std::lock_guard<std::mutex> lock(m_);
        if (!--syncing_) wake_.notify_all();
    }
private:
    std::mutex m_;
    std::condition_variable wake_;
    size_t gated_ = 0, waiting_ = 0, syncing_ = 0;   // flushes inside their gate, and waiting calls queued and running
};
inline GateFence& gate_fence() {
    static GateFence f;
    return f;
}
// Held while streams stand at a wait that this thread itself ends: no call that waits on a stream begins meanwhile, and those under way end first.
struct Gated {
    Gated() { gate_fence().gate_enter(); }
    ~Gated() { gate_fence().gate_leave(); }
    Gated(const Gated&) = delete;
    Gated& operator=(const Gated&) = delete;
};
// Keeps a group's flush of a held sum apart from frees, process wide (docs/src/backends-gpu.md, Held sums).
// A free waits for every stream of its device under a runtime lock, which the next member's launch takes.
inline GateFence& sum_fence() {
    static GateFence f;
    return f;
}
// Held while a group's members launch their parts of one sum one after another: it marks the members so their own flushes issue only their own work (group_flush_) and holds the sum fence.
// Where a member times it holds the gate fence too, once for the group, since a call let in between two members' gates waits for the first part and holds the second (docs/src/backends-gpu.md, Held sums).
template <class Api>
class GroupFlush {
public:
    GroupFlush(const std::vector<GpuBackend<Api>*>& members, bool on) : members_(members), on_(on) {
        if (!on_) return;
        for (const GpuBackend<Api>* b : members_) gates_ |= b->timing_;
        // The order Fenced takes them in.
        sum_fence().gate_enter();
        if (gates_) gate_fence().gate_enter();
        for (GpuBackend<Api>* b : members_) b->group_flush_ = true;
    }
    ~GroupFlush() {
        if (!on_) return;
        for (GpuBackend<Api>* b : members_) b->group_flush_ = false;
        if (gates_) gate_fence().gate_leave();
        sum_fence().gate_leave();
    }
    GroupFlush(const GroupFlush&) = delete;
    GroupFlush& operator=(const GroupFlush&) = delete;
private:
    const std::vector<GpuBackend<Api>*>& members_;
    const bool on_;
    bool gates_ = false;   // a member times, so its flushes run inside the gate fence
};
// Held around a runtime call that may wait on a stream: a synchronise, a free, an unregister or a teardown; all but a synchronise also wait out a group's flush of a held sum (sum_fence).
// The locks go in one order, a copy ring's mutex (Copies::m), the sum fence, the gate fence, so nothing inside a Fenced or a GroupFlush takes that mutex but a look at a ticket whose event query failed (docs/src/backends-gpu.md).
struct Fenced {
    explicit Fenced(bool frees = true) : frees_(frees) {
        if (frees_) sum_fence().sync_enter();
        gate_fence().sync_enter();
    }
    ~Fenced() {
        gate_fence().sync_leave();
        if (frees_) sum_fence().sync_leave();
    }
    Fenced(const Fenced&) = delete;
    Fenced& operator=(const Fenced&) = delete;
    const bool frees_;
};

} // namespace
} // namespace backend
