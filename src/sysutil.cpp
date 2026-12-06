// Windows process tuning for low per-token latency: keep the host thread on the performance cores and out of
// power throttling (background processes otherwise drift onto a hybrid CPU's efficiency cores).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

// logical processors (group 0) of the cores with the highest efficiency class: the P-cores of a hybrid CPU, every
// core of a uniform one; 0 if unknown
static unsigned long long perf_core_mask() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (!len) return 0;
    std::vector<char> buf(len);
    auto* first = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &len)) return 0;
    BYTE best = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (p->Processor.EfficiencyClass > best) best = p->Processor.EfficiencyClass;
        off += p->Size;
    }
    unsigned long long mask = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (p->Processor.EfficiencyClass == best)
            for (WORD g = 0; g < p->Processor.GroupCount; ++g)
                if (p->Processor.GroupMask[g].Group == 0) mask |= (unsigned long long)p->Processor.GroupMask[g].Mask;
        off += p->Size;
    }
    return mask;
}

void tune_process_for_latency(bool verbose) {
    // MODELATOR_CPU_MASK (hex) overrides the automatic performance-core mask
    unsigned long long mask = perf_core_mask();
    if (const char* m = getenv("MODELATOR_CPU_MASK")) mask = strtoull(m, nullptr, 16);
    HANDLE proc = GetCurrentProcess();
    DWORD_PTR pm = 0, sm = 0;
    GetProcessAffinityMask(proc, &pm, &sm);
    if (mask && (mask & sm)) SetProcessAffinityMask(proc, (DWORD_PTR)(mask & sm));
    PROCESS_POWER_THROTTLING_STATE pt = {};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    pt.StateMask = 0;  // opt out
    SetProcessInformation(proc, ProcessPowerThrottling, &pt, sizeof(pt));
    SetPriorityClass(proc, ABOVE_NORMAL_PRIORITY_CLASS);
    if (verbose) fprintf(stderr, "[modelator] host pinned to cpu mask 0x%llx, power throttling off\n", (unsigned long long)(mask & sm));
}

// Read [offset, offset+n) of a file into newly allocated private memory (sequential, large reads).
void* read_file_region(const char* path, unsigned long long offset, size_t n, bool verbose) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE) return nullptr;
    void* buf = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { CloseHandle(f); return nullptr; }
    LARGE_INTEGER li; li.QuadPart = (LONGLONG)offset;
    SetFilePointerEx(f, li, nullptr, FILE_BEGIN);
    const size_t chunk = 64ull << 20;
    size_t done = 0;
    while (done < n) {
        DWORD want = (DWORD)((n - done) < chunk ? (n - done) : chunk), got = 0;
        if (!ReadFile(f, (char*)buf + done, want, &got, nullptr) || got == 0) { VirtualFree(buf, 0, MEM_RELEASE); CloseHandle(f); return nullptr; }
        done += got;
    }
    CloseHandle(f);
    if (verbose) fprintf(stderr, "[modelator] loaded %.2f GB of %s into RAM\n", n / 1e9, path);
    return buf;
}
