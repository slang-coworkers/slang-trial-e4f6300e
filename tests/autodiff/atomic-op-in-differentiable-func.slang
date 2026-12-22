//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type

// Atomic operations inside a differentiable function are non-differentiable
// side effects: the mutation of the atomic destination must not crash
// auto-diff (previously E41901 "unsupported L-value for auto differentiation"
// followed by an internal compiler error), and the derivative must flow
// around the atomic unchanged.
//
// Like other non-differentiable side effects (e.g. a store to a buffer), the
// atomic runs in the primal stream: `fwd_diff` keeps it alongside the
// differentiated computation.

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

//TEST_INPUT:ubuffer(data=[0], stride=4):out,name=counterBufferA
RWStructuredBuffer<Atomic<uint>> counterBufferA;

//TEST_INPUT:ubuffer(data=[0], stride=4):out,name=counterBufferB
RWStructuredBuffer<Atomic<uint>> counterBufferB;

[Differentiable]
float squareCounterA(float x)
{
    counterBufferA[0].add(1u);
    return x * x;
}

[Differentiable]
float squareCounterB(float x)
{
    // Use the returned prior value so the atomic's result feeds (and is
    // annihilated in) the differentiable computation.
    uint originalValue = counterBufferB[0].add(2u);
    return x * x + float(originalValue) * 0.0f;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    float x = 5.0f;

    // Forward mode: d(x * x) = 2 * x = 10. The atomic side effect runs
    // alongside: counter A gains 1, counter B gains 2.
    var dpA = diffPair(x, 1.0f);
    let rA = fwd_diff(squareCounterA)(dpA);

    var dpB = diffPair(x, 1.0f);
    let rB = fwd_diff(squareCounterB)(dpB);

    // Backward mode: d(x * x) seeded with 1 is 2 * x = 10.
    var dpBwdA = diffPair(x);
    bwd_diff(squareCounterA)(dpBwdA, 1.0f);

    var dpBwdB = diffPair(x);
    bwd_diff(squareCounterB)(dpBwdB, 1.0f);

    outputBuffer[0] = rA.d; // CHECK: 10.000000
    outputBuffer[1] = rB.d; // CHECK: 10.000000
    outputBuffer[2] = dpBwdA.d; // CHECK: 10.000000
    outputBuffer[3] = dpBwdB.d; // CHECK: 10.000000

    // Read the counters back without modifying them (`.add(0u)` returns the
    // prior value). Both fwd_diff calls above ran their atomic exactly once.
    outputBuffer[4] = float(counterBufferA[0].add(0u)); // CHECK: 1.000000
    outputBuffer[5] = float(counterBufferB[0].add(0u)); // CHECK: 2.000000
}
