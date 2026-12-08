#pragma once

#define VEC2_SCALE_DEFAULT 3
#define VEC2_LEN_SQ(v) (((v).x) * ((v).x) + ((v).y) * ((v).y))

typedef struct {
    int x;
    int y;
} vec2_Vec2;

/* Compiled in libvec2.dylib / libvec2.so */
int vec2_dot(const vec2_Vec2 *a, const vec2_Vec2 *b);
void vec2_scale(vec2_Vec2 *v, int k);

/* Header-only static inline helper compiled transparently by Dark */
static inline int vec2_manhattan(const vec2_Vec2 *v) {
    int ax = v->x < 0 ? -v->x : v->x;
    int ay = v->y < 0 ? -v->y : v->y;
    return ax + ay;
}

static inline int vec2_clamp_i32(int val, int lo, int hi) {
    return val < lo ? lo : (val > hi ? hi : val);
}
