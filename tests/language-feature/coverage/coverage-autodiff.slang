// Shader coverage instrumentation and auto-diff must compose: the counting
// coverage modes turn every function's markers into atomic counter
// increments, and differentiating a function used to crash with E41901
// followed by an internal compiler error. Compile a differentiated
// function with all three counting coverage modes.

//TEST:SIMPLE(filecheck=CHECK):-target spirv-asm -stage compute -entry computeMain -trace-coverage -trace-function-coverage -trace-branch-coverage

RWStructuredBuffer<float> floatBuffer;

[Differentiable]
float square(float x)
{
    if (x > 0.0f)
    {
        return x * x;
    }
    return 0.0f;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    var dp = diffPair(2.0f, 1.0f);
    fwd_diff(square)(dp);
    floatBuffer[0] = dp.d;

    var dpBwd = diffPair(2.0f);
    bwd_diff(square)(dpBwd, 1.0f);
    floatBuffer[1] = dpBwd.d;
}

// The synthesized coverage buffer and its atomic counters must be present.
//CHECK: __slang_coverage
//CHECK: OpAtomicIAdd
