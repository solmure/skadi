@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<i32>;

// Each row tests a different packed width against the same input words.
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let bits = select(4u, 8u, id.y == 1u);
    let mask = (1u << bits) - 1u;
    let midpoint = i32(1u << (bits - 1u));
    var total = 0i;
    for (var j = 0u; j < 32u / bits; j++) {
        let value = i32((words[id.x] >> (j * bits)) & mask) - midpoint;
        total += value * (i32(j) + 1);
    }
    output[id.y * arrayLength(&words) + id.x] = total;
}
