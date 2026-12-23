// The words of a prompt's picks at one layer: its rows, the sum of its tail's weights, then a count an expert over all rows and one over the tail, in kSeenOne a row (kernels/f32_expert_expect.h).
const uint kSeenRows = 0u, kSeenTail = 1u, kSeenHead = 2u;
const float kSeenOne = 1048576.0;
