// include/moengine/kernels/spin_pause.cuh - device-side backoff hint for doorbell polling.
#pragma once

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
    __nanosleep(100);
}
