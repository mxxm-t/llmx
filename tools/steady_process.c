// Preloaded into cicc by tools/code_compare.py so that one input gives one text: mappings and the break lie at fixed addresses, every clock answers from a counter, and the process number is the same in every run.
#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/times.h>
#include <time.h>
#include <unistd.h>

static char *next_map = (char *)0x200000000000ull;
static char *const break_base = (char *)0x100000000000ull;
static char *break_now;
static long passed_on, ticks;
static volatile int busy;

static void say(const char *text) {
    if (write(2, text, strlen(text)) < 0) _exit(96);
}
static void lock(void) {
    while (__sync_lock_test_and_set(&busy, 1)) {}
}
static void unlock(void) { __sync_lock_release(&busy); }
static void *map(void *at, size_t size, int prot, int flags, int fd, off_t offset) {
    return (void *)syscall(SYS_mmap, at, size, prot, flags, fd, offset);
}

void *mmap(void *at, size_t size, int prot, int flags, int fd, off_t offset) {
    // A caller's own address is not moved, and the closing line counts it.
    if (at || (flags & MAP_FIXED)) {
        __sync_fetch_and_add(&passed_on, 1);
        return map(at, size, prot, flags, fd, offset);
    }
    lock();
    char *place = next_map;
    next_map += (size + 4095) & ~(size_t)4095;
    unlock();
    if (map(place, size, prot, flags | MAP_FIXED_NOREPLACE, fd, offset) != (void *)place) {
        say("steady: a fixed address was not given\n");
        _exit(97);
    }
    return place;
}
void *mmap64(void *at, size_t size, int prot, int flags, int fd, off_t offset) { return mmap(at, size, prot, flags, fd, offset); }

void *sbrk(intptr_t size) {
    lock();
    if (!break_now) {
        break_now = map(break_base, 1ull << 34, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (break_now != break_base) {
            say("steady: no room for the break\n");
            _exit(98);
        }
    }
    char *old = break_now;
    break_now += size;
    unlock();
    return old;
}

static long tick(void) { return __sync_add_and_fetch(&ticks, 1); }
time_t time(time_t *out) {
    tick();
    if (out) *out = 1700000000;
    return 1700000000;
}
int gettimeofday(struct timeval *out, void *zone) {
    (void)zone;
    out->tv_sec = 1700000000;
    out->tv_usec = tick() % 1000000;
    return 0;
}
int clock_gettime(clockid_t clock_id, struct timespec *out) {
    (void)clock_id;
    const long now = tick();
    out->tv_sec = 1700000000 + now / 1000;
    out->tv_nsec = now % 1000 * 1000000;
    return 0;
}
clock_t clock(void) { return tick() * 1000; }
int getrusage(int who, struct rusage *out) {
    (void)who;
    memset(out, 0, sizeof *out);
    out->ru_utime.tv_usec = tick() % 1000000;
    return 0;
}
clock_t times(struct tms *out) {
    const long now = tick();
    if (out) {
        memset(out, 0, sizeof *out);
        out->tms_utime = now;
    }
    return now;
}

// cicc writes the process number into the names of a unit's internal symbols on some targets.
pid_t getpid(void) { return 1000; }

__attribute__((destructor)) static void report(void) {
    say(passed_on ? "steady: a mapping was passed on\n" : !ticks ? "steady: no clock was read\n" : "steady: every mapping placed\n");
}
