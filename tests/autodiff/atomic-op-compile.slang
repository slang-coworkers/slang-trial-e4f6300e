//TEST:SIMPLE(filecheck=CHECK):-target spirv-asm -stage compute -entry computeMain

// Compiles differentiated versions of functions that use the atomic
// operation family. Before the fix, any atomic operation in a
// differentiable function crashed auto-diff with E41901 followed by an
// internal compiler error; the atomics below must survive
// differentiation as non-differentiable side effects.

RWStructuredBuffer<float> floatBuffer;
RWStructuredBuffer<uint> counters;
RWTexture2D<uint> tex;

groupshared uint gsCounter;

[Differentiable]
float useAtomics(float x)
{
    InterlockedAdd(counters[0], 1u);
    uint old;
    InterlockedAdd(counters[1], 2u, old);
    uint orig;
    InterlockedCompareExchange(counters[2], 0u, 5u, orig);
    InterlockedAdd(tex[int2(0, 0)], 1u);
    InterlockedAdd(gsCounter, 1u);
    return x * x + float(old) * 0.0f;
}

// A `no_diff`-wrapped atomic must not hit the unsupported-L-value path
// either; it lowers to the same IR atomic op.
[Differentiable]
float noDiffAtomic(float x)
{
    no_diff(InterlockedAdd(counters[4], 1u));
    return x * x;
}

[Differentiable]
float atomicInLoop(float x)
{
    float acc = 0.0f;
    for (int i = 0; i < 4; i++)
    {
        InterlockedAdd(counters[3], 1u);
        acc += x;
    }
    return acc;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    var dpFwd = diffPair(2.0f, 1.0f);
    fwd_diff(useAtomics)(dpFwd);
    floatBuffer[0] = dpFwd.d;

    var dpBwd = diffPair(2.0f);
    bwd_diff(useAtomics)(dpBwd, 1.0f);
    floatBuffer[1] = dpBwd.d;

    var dpLoop = diffPair(2.0f);
    bwd_diff(atomicInLoop)(dpLoop, 1.0f);
    floatBuffer[2] = dpLoop.d;

    var dpNoDiff = diffPair(2.0f, 1.0f);
    fwd_diff(noDiffAtomic)(dpNoDiff);
    floatBuffer[3] = dpNoDiff.d;
}

// The atomics must be kept through auto-diff and lowered to their
// SPIR-V counterparts.
//CHECK-DAG: OpAtomicIAdd
//CHECK-DAG: OpAtomicCompareExchange
