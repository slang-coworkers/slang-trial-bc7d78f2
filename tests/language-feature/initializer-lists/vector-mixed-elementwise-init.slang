// A braces initializer that mixes scalars and (sub-)vectors to initialize a
// vector is consumed element-wise: a `vector<T,K>` argument contributes its
// K elements in order, and elements the list does not cover are
// default-initialized (tail-padded with zero), exactly like an all-scalar
// list that stops short. The initializer must not resolve through a vector
// constructor overload by splatting a scalar argument across a whole
// `vector` parameter, which duplicated the scalar instead:
//
//     int4 v = { 1, int2(2, 3) };   // used to produce { 1, 1, 2, 3 }
//     int4 v = { int2(1, 2), 3 };   // used to produce { 1, 2, 3, 3 }
//
// Lists that fill the vector exactly keep resolving through the ordinary
// constructor overloads, and so does a lone scalar (the splat constructor);
// those results are unchanged. Note the constructor-call form
// `int4(1, int2(2, 3))` is a different construct from the brace initializer
// and keeps its own overload-resolution semantics.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type

//TEST_INPUT: set outputBuffer = out ubuffer(data=[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0], stride=4)
RWStructuredBuffer<int> outputBuffer;

int4 encode4(int4 v)
{
    return v;
}

struct Wrapper
{
    int4 v;
    int tail;
}

void test()
{
    // An all-scalar list that stops short already tail-pads: unchanged.
    int4 v0 = { 1, 2, 3 };
    outputBuffer[0] = v0.x; // CHECK: 1
    outputBuffer[1] = v0.y; // CHECK: 2
    outputBuffer[2] = v0.z; // CHECK: 3
    outputBuffer[3] = v0.w; // CHECK: 0

    // A scalar followed by a vector: element-wise, then tail-pad.
    int4 v1 = { 1, int2(2, 3) };
    outputBuffer[4] = v1.x; // CHECK: 1
    outputBuffer[5] = v1.y; // CHECK: 2
    outputBuffer[6] = v1.z; // CHECK: 3
    outputBuffer[7] = v1.w; // CHECK: 0

    // A vector followed by a scalar: element-wise, then tail-pad.
    int4 v2 = { int2(1, 2), 3 };
    outputBuffer[8] = v2.x;  // CHECK: 1
    outputBuffer[9] = v2.y;  // CHECK: 2
    outputBuffer[10] = v2.z; // CHECK: 3
    outputBuffer[11] = v2.w; // CHECK: 0

    // Lists that fill the vector exactly are unchanged.
    int4 v3 = { 1, int2(2, 3), 4 };
    outputBuffer[12] = v3.x; // CHECK: 1
    outputBuffer[13] = v3.y; // CHECK: 2
    outputBuffer[14] = v3.z; // CHECK: 3
    outputBuffer[15] = v3.w; // CHECK: 4

    int4 v4 = { int2(1, 2), int2(3, 4) };
    outputBuffer[16] = v4.x; // CHECK: 1
    outputBuffer[17] = v4.y; // CHECK: 2
    outputBuffer[18] = v4.z; // CHECK: 3
    outputBuffer[19] = v4.w; // CHECK: 4

    // A lone scalar still splats through the scalar constructor.
    int4 v5 = { 9 };
    outputBuffer[20] = v5.x; // CHECK: 9
    outputBuffer[21] = v5.y; // CHECK: 9
    outputBuffer[22] = v5.z; // CHECK: 9
    outputBuffer[23] = v5.w; // CHECK: 9

    // Two scalars keep the all-scalar short-list behavior.
    int4 v6 = { 7, 8 };
    outputBuffer[24] = v6.x; // CHECK: 7
    outputBuffer[25] = v6.y; // CHECK: 8
    outputBuffer[26] = v6.z; // CHECK: 0
    outputBuffer[27] = v6.w; // CHECK: 0

    // A lone vector tail-pads instead of failing to match a constructor.
    int4 v7 = { int2(5, 6) };
    outputBuffer[28] = v7.x; // CHECK: 5
    outputBuffer[29] = v7.y; // CHECK: 6
    outputBuffer[30] = v7.z; // CHECK: 0
    outputBuffer[31] = v7.w; // CHECK: 0

    // A three-element vector tail-pads its single missing element.
    int4 v8 = { int3(7, 8, 9) };
    outputBuffer[32] = v8.x; // CHECK: 7
    outputBuffer[33] = v8.y; // CHECK: 8
    outputBuffer[34] = v8.z; // CHECK: 9
    outputBuffer[35] = v8.w; // CHECK: 0

    // The same rules apply when the list initializes a vector-typed
    // parameter of a function call.
    int4 v9 = encode4({ 1, int2(2, 3) });
    outputBuffer[36] = v9.x; // CHECK: 1
    outputBuffer[37] = v9.y; // CHECK: 2
    outputBuffer[38] = v9.z; // CHECK: 3
    outputBuffer[39] = v9.w; // CHECK: 0

    // ... and a vector field of a struct, through a nested initializer.
    Wrapper w = { { 1, int2(2, 3) }, 5 };
    outputBuffer[40] = w.v.x;  // CHECK: 1
    outputBuffer[41] = w.v.y;  // CHECK: 2
    outputBuffer[42] = w.v.z;  // CHECK: 3
    outputBuffer[43] = w.v.w;  // CHECK: 0
    outputBuffer[44] = w.tail; // CHECK: 5

    // A mixed list with convertible element types flattens element-wise.
    float4 f0 = { 1.0, int2(2, 3) };
    outputBuffer[45] = int(f0.x); // CHECK: 1
    outputBuffer[46] = int(f0.y); // CHECK: 2
    outputBuffer[47] = int(f0.z); // CHECK: 3
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    test();
}
