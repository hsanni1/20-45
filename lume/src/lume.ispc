// lume: a small path tracer written for this film. Embree does the ray casting, ISPC runs 16 paths at a time.
#include "../include/embree4/rtcore.isph"
#include "shared.h"
#undef PI
#define PI 3.14159265358979f
#define INV_PI 0.318309886183791f
#define INV_2PI 0.159154943091895f
typedef float<3> float3; typedef float<2> float2; typedef float<4> float4;

inline float log2(float x) { return log(x) * 1.44269504f; }
inline uniform float log2(uniform float x) { return log(x) * 1.44269504f; }
inline float exp2(float x) { return exp(clamp(x * 0.69314718f, -60.0f, 60.0f)); }
inline float3 v3(float a, float b, float c) { float3 r; r.x = a; r.y = b; r.z = c; return r; }
inline float2 v2(float a, float b) { float2 r; r.x = a; r.y = b; return r; }
inline uniform float3 ld3(const uniform float a[3]) { uniform float3 r; r.x = a[0]; r.y = a[1]; r.z = a[2]; return r; }
inline float3 ld3v(const uniform float a[3]) { float3 r; r.x = a[0]; r.y = a[1]; r.z = a[2]; return r; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float3 cross(float3 a, float3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline float len(float3 a) { return sqrt(dot(a, a)); }
inline float3 norm(float3 a) { return a * rsqrt(max(dot(a, a), 1e-24f)); }
inline float lum(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
inline float maxc(float3 c) { return max(c.x, max(c.y, c.z)); }
inline float3 mix3(float3 a, float3 b, float t) { return a + (b - a) * t; }
inline float sexp(float x) { return exp(clamp(x, -60.0f, 60.0f)); } // the fast exp overflows on huge arguments
inline float3 exp3(float3 a) { return v3(sexp(a.x), sexp(a.y), sexp(a.z)); }
inline float3 abs3(float3 a) { return v3(abs(a.x), abs(a.y), abs(a.z)); }
inline float3 min3(float3 a, float b) { return v3(min(a.x, b), min(a.y, b), min(a.z, b)); }
inline float3 max3(float3 a, float b) { return v3(max(a.x, b), max(a.y, b), max(a.z, b)); }
inline float sat(float x) { return clamp(x, 0.0f, 1.0f); }
inline bool badf(float x) { return (intbits(x) & 0x7f800000) == 0x7f800000; }
inline float azim(float y, float x) { float e = abs(x) + abs(y) < 1e-9f ? 1e-9f : 0.0f; return atan2(y, x + e); }
inline float smooth(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }
inline float fract(float x) { return x - floor(x); }
inline void basis(float3 n, float3 &t, float3 &b) {
  float s = n.z >= 0 ? 1.0f : -1.0f; float a = -1.0f / (s + n.z); float c = n.x * n.y * a;
  t = v3(1 + s * n.x * n.x * a, s * c, -s * n.x); b = v3(c, s + n.y * n.y * a, -n.y);
}

// ---------------------------------------------------------------- random
inline unsigned int hash32(unsigned int x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
inline unsigned int hcomb(unsigned int a, unsigned int b) { return hash32(a ^ (b * 0x9e3779b9U + 0x85ebca6bU)); }
struct Rng { unsigned int seed, idx, dim; };
static uniform unsigned int g_mask;
inline float u01(unsigned int x) { return (float)(x >> 8) * 5.9604645e-8f; }
inline float2 rnd2(Rng &r) {
  unsigned int h = hcomb(r.seed, r.dim); r.dim++;
  unsigned int i = r.idx ^ ((h >> 9) & g_mask);
  return v2(u01(i * 3242174889U + h), u01(i * 2447445414U + hash32(h ^ 0x5bd1e995U)));
}

// ---------------------------------------------------------------- noise
inline float3 grad3(int x, int y, int z) {
  unsigned int h = hash32((unsigned int)x * 73856093U ^ (unsigned int)y * 19349663U ^ (unsigned int)z * 83492791U);
  return v3((float)(h & 1023) * 0.001955034f - 1, (float)((h >> 10) & 1023) * 0.001955034f - 1, (float)((h >> 20) & 1023) * 0.001955034f - 1);
}
// gradient noise in about -1..1, w = value, xyz = derivative
static float4 noised(float3 p) {
  float fx = floor(p.x), fy = floor(p.y), fz = floor(p.z);
  int ix = (int)fx, iy = (int)fy, iz = (int)fz;
  float3 f = v3(p.x - fx, p.y - fy, p.z - fz);
  float3 u = f * f * f * (f * (f * 6 - 15) + 10), du = 30 * f * f * (f * (f - 2) + 1);
  float3 ga = grad3(ix, iy, iz), gb = grad3(ix + 1, iy, iz), gc = grad3(ix, iy + 1, iz), gd = grad3(ix + 1, iy + 1, iz);
  float3 ge = grad3(ix, iy, iz + 1), gf = grad3(ix + 1, iy, iz + 1), gg = grad3(ix, iy + 1, iz + 1), gh = grad3(ix + 1, iy + 1, iz + 1);
  float va = dot(ga, f), vb = dot(gb, f - v3(1, 0, 0)), vc = dot(gc, f - v3(0, 1, 0)), vd = dot(gd, f - v3(1, 1, 0));
  float ve = dot(ge, f - v3(0, 0, 1)), vf = dot(gf, f - v3(1, 0, 1)), vg = dot(gg, f - v3(0, 1, 1)), vh = dot(gh, f - v3(1, 1, 1));
  float k1 = vb - va, k2 = vc - va, k3 = ve - va, k4 = va - vb - vc + vd, k5 = va - vc - ve + vg, k6 = va - vb - ve + vf, k7 = -va + vb + vc - vd + ve - vf - vg + vh;
  float v = va + u.x * k1 + u.y * k2 + u.z * k3 + u.x * u.y * k4 + u.y * u.z * k5 + u.z * u.x * k6 + u.x * u.y * u.z * k7;
  float3 d = ga + (gb - ga) * u.x + (gc - ga) * u.y + (ge - ga) * u.z + (ga - gb - gc + gd) * (u.x * u.y) + (ga - gc - ge + gg) * (u.y * u.z) + (ga - gb - ge + gf) * (u.z * u.x) + (gb - ga + gc - gd + ge - gf - gg + gh) * (u.x * u.y * u.z);
  d.x += du.x * (k1 + u.y * k4 + u.z * k6 + u.y * u.z * k7);
  d.y += du.y * (k2 + u.z * k5 + u.x * k4 + u.z * u.x * k7);
  d.z += du.z * (k3 + u.x * k6 + u.y * k5 + u.x * u.y * k7);
  float4 r; r.x = d.x; r.y = d.y; r.z = d.z; r.w = v; return r;
}
static float4 fbmd(float3 p, uniform int oct) {
  float4 s = {0, 0, 0, 0}; uniform float a = 0.6f, f = 1;
  for (uniform int i = 0; i < oct; i++) {
    float4 n = noised(p * f + v3(17.3f * i, 9.1f * i, 4.7f * i));
    s.w += a * n.w; s.x += a * f * n.x; s.y += a * f * n.y; s.z += a * f * n.z; a *= 0.5f; f *= 2.03f;
  }
  return s;
}

// ---------------------------------------------------------------- textures
static float4 tex1(const uniform Tex * uniform T, float u, float v, float lod) {
  int l = clamp((int)floor(lod), 0, T->levels - 1);
  int w = max(1, T->w >> l), h = max(1, T->h >> l), o = T->off[l];
  float x = fract(u) * w - 0.5f, y = fract(1 - v) * h - 0.5f;
  float fx = floor(x), fy = floor(y); int x0 = (int)fx, y0 = (int)fy; float tx = x - fx, ty = y - fy;
  int x1 = x0 + 1, y1 = y0 + 1;
  x0 = x0 < 0 ? x0 + w : x0; y0 = y0 < 0 ? y0 + h : y0; x1 = x1 >= w ? x1 - w : x1; y1 = y1 >= h ? y1 - h : y1; x0 = clamp(x0, 0, w - 1); x1 = clamp(x1, 0, w - 1); y0 = clamp(y0, 0, h - 1); y1 = clamp(y1, 0, h - 1);
  #pragma ignore warning(perf)
  unsigned int a = T->d[o + y0 * w + x0];
  #pragma ignore warning(perf)
  unsigned int b = T->d[o + y0 * w + x1];
  #pragma ignore warning(perf)
  unsigned int c = T->d[o + y1 * w + x0];
  #pragma ignore warning(perf)
  unsigned int d = T->d[o + y1 * w + x1];
  float wa = (1 - tx) * (1 - ty), wb = tx * (1 - ty), wc = (1 - tx) * ty, wd = tx * ty;
  float4 r; uniform float k = 1.0f / 255;
  r.x = k * (wa * (float)(int)(a & 255) + wb * (float)(int)(b & 255) + wc * (float)(int)(c & 255) + wd * (float)(int)(d & 255));
  r.y = k * (wa * (float)(int)((a >> 8) & 255) + wb * (float)(int)((b >> 8) & 255) + wc * (float)(int)((c >> 8) & 255) + wd * (float)(int)((d >> 8) & 255));
  r.z = k * (wa * (float)(int)((a >> 16) & 255) + wb * (float)(int)((b >> 16) & 255) + wc * (float)(int)((c >> 16) & 255) + wd * (float)(int)((d >> 16) & 255));
  r.w = k * (wa * (float)(int)(a >> 24) + wb * (float)(int)(b >> 24) + wc * (float)(int)(c >> 24) + wd * (float)(int)(d >> 24));
  if (T->srgb) {
    r.x = r.x * (r.x * (r.x * 0.305306011f + 0.682171111f) + 0.012522878f);
    r.y = r.y * (r.y * (r.y * 0.305306011f + 0.682171111f) + 0.012522878f);
    r.z = r.z * (r.z * (r.z * 0.305306011f + 0.682171111f) + 0.012522878f);
  }
  return r;
}
static float4 texq(const uniform Globals * uniform G, int id, float2 uv, float lodb) {
  float4 r = {1, 1, 1, 1};
  foreach_unique (t in id) {
    if (t >= 0) {
      const uniform Tex * uniform T = &G->tex[t];
      uniform float ls = 0.5f * log2((uniform float)T->w * (uniform float)T->h);
      float4 q = tex1(T, uv.x, uv.y, lodb + ls);
      r = q;
    }
  }
  return r;
}

// ---------------------------------------------------------------- environment
inline float3 env_fetch(const uniform Env * uniform E, float3 d) {
  float u = fract(azim(d.y, d.x) * INV_2PI + E->rot), v = acos(clamp(d.z, -1.0f, 1.0f)) * INV_PI;
  float x = u * E->w - 0.5f, y = clamp(v * E->h - 0.5f, 0.0f, E->h - 1.001f);
  float fx = floor(x), fy = floor(y); int x0 = (int)fx, y0 = (int)fy; float tx = x - fx, ty = y - fy; int x1 = x0 + 1;
  x0 = x0 < 0 ? x0 + E->w : x0; x1 = x1 >= E->w ? x1 - E->w : x1; x0 = clamp(x0, 0, E->w - 1); x1 = clamp(x1, 0, E->w - 1); y0 = clamp(y0, 0, E->h - 1); int y1 = min(y0 + 1, E->h - 1);
  int a = 3 * (y0 * E->w + x0), b = 3 * (y0 * E->w + x1), c = 3 * (y1 * E->w + x0), e = 3 * (y1 * E->w + x1);
  float wa = (1 - tx) * (1 - ty), wb = tx * (1 - ty), wc = (1 - tx) * ty, wd = tx * ty;
  const uniform float * uniform D = E->d; float3 r;
  #pragma ignore warning(perf)
  r.x = wa * D[a] + wb * D[b] + wc * D[c] + wd * D[e];
  #pragma ignore warning(perf)
  r.y = wa * D[a + 1] + wb * D[b + 1] + wc * D[c + 1] + wd * D[e + 1];
  #pragma ignore warning(perf)
  r.z = wa * D[a + 2] + wb * D[b + 2] + wc * D[c + 2] + wd * D[e + 2];
  return r * E->gain;
}
inline int bsearch_cdf(const uniform float * uniform c, int base, uniform int n, float x) {
  int lo = 0, hi = n; // c[base+0]=0 .. c[base+n]=1
  for (uniform int k = 0; (1 << k) < n + 1; k++) { int m = (lo + hi) >> 1;
    #pragma ignore warning(perf)
    float cm = c[base + m]; bool g = cm <= x; lo = g ? m : lo; hi = g ? hi : m; }
  return min(lo, n - 1);
}
static float3 env_sample(const uniform Env * uniform E, float2 xi, float &pdf) {
  int y = bsearch_cdf(E->cdfV, 0, E->ch, xi.x);
  #pragma ignore warning(perf)
  float c0 = E->cdfV[y];
  #pragma ignore warning(perf)
  float c1 = E->cdfV[y + 1];
  int rb = y * (E->cw + 1); int x = bsearch_cdf(E->cdfU, rb, E->cw, xi.y);
  #pragma ignore warning(perf)
  float d0 = E->cdfU[rb + x];
  #pragma ignore warning(perf)
  float d1 = E->cdfU[rb + x + 1];
  float fy = (xi.x - c0) / max(c1 - c0, 1e-12f), fx = (xi.y - d0) / max(d1 - d0, 1e-12f);
  float v = (y + sat(fy)) / E->ch, u = (x + sat(fx)) / E->cw;
  float th = v * PI, ph = (u - E->rot) * 2 * PI, st = sin(th);
  pdf = (c1 - c0) * E->ch * (d1 - d0) * E->cw / max(2 * PI * PI * st, 1e-6f);
  return v3(st * cos(ph), st * sin(ph), cos(th));
}
inline float env_pdf(const uniform Env * uniform E, float3 d) {
  float u = fract(azim(d.y, d.x) * INV_2PI + E->rot), ct = clamp(d.z, -1.0f, 1.0f), v = acos(ct) * INV_PI;
  int y = clamp((int)(v * E->ch), 0, E->ch - 1), x = clamp((int)(u * E->cw), 0, E->cw - 1); int rb = y * (E->cw + 1) + x;
  #pragma ignore warning(perf)
  float pv = E->cdfV[y + 1] - E->cdfV[y];
  #pragma ignore warning(perf)
  float pu = E->cdfU[rb + 1] - E->cdfU[rb];
  return pv * E->ch * pu * E->cw / max(2 * PI * PI * sqrt(max(0.0f, 1 - ct * ct)), 1e-6f);
}

// ---------------------------------------------------------------- bsdf
struct Surf { float3 p, n, ng, base, F0, emit; float rough, metal, coat, coatRough, trans, sheen, pS, pC, pT; };
inline float D_ggx(float nh, float a2) { float d = nh * nh * (a2 - 1) + 1; return a2 * INV_PI / max(d * d, 1e-12f); }
inline float G1_ggx(float c, float a2) { return 2 * c / (c + sqrt(a2 + (1 - a2) * c * c)); }
inline float3 schlick(float3 F0, float c) { float x = sat(1 - c), x2 = x * x, f = x2 * x2 * x; return F0 + (1 - F0) * f; }
inline float schlick1(float F0, float c) { float x = sat(1 - c), x2 = x * x; return F0 + (1 - F0) * x2 * x2 * x; }
static float3 vndf(float3 wo, float a, float2 u) {
  float3 wi = norm(v3(a * wo.x, a * wo.y, wo.z)); float phi = 2 * PI * u.x, z = (1 - u.y) * (1 + wi.z) - wi.z, st = sqrt(sat(1 - z * z));
  float3 h = v3(st * cos(phi) + wi.x, st * sin(phi) + wi.y, z + wi.z); return norm(v3(a * h.x, a * h.y, max(h.z, 1e-6f)));
}
inline void surf_prep(Surf &s, float3 wo) {
  float nv = max(dot(s.n, wo), 1e-3f); float3 F = schlick(s.F0, nv); float fs = lum(F), kd = lum(s.base) * (1 - s.metal) * (1 - fs);
  float fc = s.coat * schlick1(0.04f, nv);
  float tot = fs + kd + fc + 1e-6f; s.pS = clamp(fs / tot, 0.05f, 0.98f); s.pC = s.coat > 0 ? clamp(fc / tot, 0.08f, 0.6f) : 0; s.pS *= (1 - s.pC); s.pT = s.trans;
}
// returns f*cos and pdf
static void bsdf_eval(const Surf &s, float3 wo, float3 wi, uniform float amin, float3 &f, float &pdf) {
  float nv = max(dot(s.n, wo), 1e-3f), nl = dot(s.n, wi); f = v3(0, 0, 0); pdf = 0; float3 kd = s.base * (1 - s.metal);
  float pD = 1 - s.pS - s.pC;
  if (nl > 1e-5f) {
    float3 h = norm(wo + wi); float nh = dot(s.n, h), vh = max(dot(wo, h), 0.0f);
    float a = max(s.rough * s.rough, amin), a2 = a * a, D = D_ggx(nh, a2), Gv = G1_ggx(nv, a2), Gl = G1_ggx(nl, a2);
    float3 F = schlick(s.F0, vh); float k = D * Gv / (4 * nv); f = F * (k * Gl);
    pdf = s.pS * k; float att = 1;
    if (s.pC > 0) {
      float ca = max(s.coatRough * s.coatRough, amin), c2 = ca * ca, Dc = D_ggx(nh, c2), Gcv = G1_ggx(nv, c2), kc = Dc * Gcv / (4 * nv), Fc = s.coat * schlick1(0.04f, vh);
      att = 1 - Fc; f = f * att + Fc * kc * G1_ggx(nl, c2); pdf += s.pC * kc;
    }
    float dm = (1 - lum(F)) * att * (1 - s.trans) * INV_PI * nl; f = f + kd * dm; pdf += pD * (1 - s.pT) * nl * INV_PI;
    if (s.sheen > 0) { float x = sat(1 - vh); f = f + mix3(v3(1, 1, 1), s.base, 0.5f) * (s.sheen * x * x * x * x * x * nl); }
  } else if (s.trans > 0) {
    f = kd * (s.trans * INV_PI * -nl); pdf = pD * s.pT * -nl * INV_PI;
  }
}
static float3 bsdf_sample(const Surf &s, float3 wo, float pick, float2 u) {
  float3 t, b; basis(s.n, t, b); float3 wi;
  if (pick < s.pS + s.pC) {
    float r = pick < s.pS ? s.rough : s.coatRough; float a = max(r * r, 1e-4f);
    float3 wl = v3(dot(wo, t), dot(wo, b), max(dot(wo, s.n), 1e-3f)); float3 h = vndf(wl, a, u); float3 l = h * (2 * dot(wl, h)) - wl;
    wi = t * l.x + b * l.y + s.n * l.z;
  } else {
    float r = sqrt(u.x), ph = 2 * PI * u.y, z = sqrt(max(0.0f, 1 - u.x)); float q = (pick - s.pS - s.pC) / max(1 - s.pS - s.pC, 1e-6f);
    if (q < s.pT) z = -z; wi = t * (r * cos(ph)) + b * (r * sin(ph)) + s.n * z;
  }
  return norm(wi);
}

// ---------------------------------------------------------------- lights
static float light_w(const uniform Light * uniform l, float3 p, float3 n, float tr) {
  float3 d = ld3v(l->c) - p; float d2 = max(dot(d, d), l->area * 0.08f); float3 w = norm(d);
  float cs = dot(n, w); cs = tr > 0 ? max(cs, -cs * tr) : cs; cs = max(cs + 0.25f, 0.0f);
  float cl = l->type == 1 ? 1.0f : (l->two ? abs(dot(w, ld3v(l->n))) : max(-dot(w, ld3v(l->n)), 0.0f)) + 0.05f;
  return lum(ld3v(l->L)) * l->area * cs * cl / d2;
}
static float light_pdf(const uniform Light * uniform l, float3 p, float3 wi, float dist) {
  if (l->type == 1) { float3 d = ld3v(l->c) - p; float d2 = dot(d, d), s2 = min(l->r * l->r / d2, 0.9999f); return INV_2PI / max(1 - sqrt(1 - s2), 1e-7f); }
  float cl = abs(dot(wi, ld3v(l->n))); return dist * dist / max(cl * l->area, 1e-7f);
}
static float3 light_sample(const uniform Light * uniform l, float3 p, float2 u, float3 &wi, float &dist, float &pdf) {
  float3 L = ld3v(l->L);
  if (l->type == 1) {
    float3 d = ld3v(l->c) - p; float d2 = dot(d, d), dl = sqrt(d2), s2 = min(l->r * l->r / d2, 0.9999f), cm = sqrt(1 - s2); float c = 1 - u.x * (1 - cm), s = sqrt(max(0.0f, 1 - c * c)), ph = 2 * PI * u.y;
    float3 w = d * (1 / dl), t, b; basis(w, t, b); wi = t * (s * cos(ph)) + b * (s * sin(ph)) + w * c; dist = max(dl * c - sqrt(max(0.0f, l->r * l->r - d2 * s * s)), 1e-3f); pdf = INV_2PI / max(1 - cm, 1e-7f); return L;
  }
  float3 q;
  if (l->type == 2) { float r = sqrt(u.x), ph = 2 * PI * u.y; q = ld3v(l->c) + ld3v(l->u) * (r * cos(ph)) + ld3v(l->v) * (r * sin(ph)); }
  else q = ld3v(l->c) + ld3v(l->u) * (2 * u.x - 1) + ld3v(l->v) * (2 * u.y - 1);
  float3 d = q - p; float d2 = max(dot(d, d), 1e-8f); dist = sqrt(d2); wi = d * (1 / dist); float cl = -dot(wi, ld3v(l->n)); if (l->two) cl = abs(cl);
  if (cl <= 1e-4f) { pdf = 0; return v3(0, 0, 0); }
  if (l->spot > 0) L = L * pow(cl, l->spot);
  pdf = d2 / (cl * l->area); return L;
}

// ---------------------------------------------------------------- rays
inline void set_ray(RTCRayHit &r, float3 o, float3 d, float tn, float tf, float time, uniform unsigned int mask) {
  r.ray.org_x = o.x; r.ray.org_y = o.y; r.ray.org_z = o.z; r.ray.dir_x = d.x; r.ray.dir_y = d.y; r.ray.dir_z = d.z;
  r.ray.tnear = tn; r.ray.tfar = tf; r.ray.time = time; r.ray.mask = mask; r.ray.id = 0; r.ray.flags = 0; r.hit.geomID = -1; r.hit.instID[0] = -1; r.hit.instPrimID[0] = 0; r.hit.primID = -1;
}
struct HitI { float3 p, ng, n, po, vel, tu, tv; float2 uv; float3 col; float alpha; int mat; int id; float lod; float3 tint; float seed; };

static void fetch_hit(const uniform Globals * uniform G, const RTCRayHit &rh, float3 rd, float time, float cone, HitI &h) {
  int ii = rh.hit.instID[0], ip = rh.hit.instPrimID[0], gi = rh.hit.geomID, pi = rh.hit.primID;
  #pragma ignore warning(perf)
  int pb = G->inst[ii].partBase + gi;
  #pragma ignore warning(perf)
  uniform float * varying X0 = G->inst[ii].X0;
  #pragma ignore warning(perf)
  uniform float * varying X1 = G->inst[ii].X1;
  #pragma ignore warning(perf)
  uniform float * varying Ti = G->inst[ii].tint;
  float m[12], dm[12];
  #pragma ignore warning(perf)
  for (uniform int k = 0; k < 12; k++) { m[k] = X0[ip * 12 + k]; dm[k] = 0; }
  if (X1 != NULL) {
    #pragma ignore warning(perf)
    for (uniform int k = 0; k < 12; k++) { float b = X1[ip * 12 + k]; dm[k] = b - m[k]; m[k] += dm[k] * time; }
  }
  #pragma ignore warning(perf)
  uniform u32 * varying I = G->part[pb].I;
  #pragma ignore warning(perf)
  uniform float * varying P = G->part[pb].P;
  #pragma ignore warning(perf)
  uniform float * varying Pb = G->part[pb].P1;
  #pragma ignore warning(perf)
  uniform float * varying Nn = G->part[pb].N;
  #pragma ignore warning(perf)
  uniform float * varying U = G->part[pb].UV;
  #pragma ignore warning(perf)
  uniform u32 * varying C = G->part[pb].C;
  #pragma ignore warning(perf)
  uniform u16 * varying FM = G->part[pb].FM;
  #pragma ignore warning(perf)
  int a = I[3 * pi], b = I[3 * pi + 1], c = I[3 * pi + 2];
  #pragma ignore warning(perf)
  int mt = G->part[pb].mat;
  if (FM != NULL) {
    #pragma ignore warning(perf)
    mt = mt + (int)FM[pi];
  }
  h.mat = mt; h.id = pb;
  float u = rh.hit.u, v = rh.hit.v, w = 1 - u - v;
  #pragma ignore warning(perf)
  float3 pa = v3(P[3 * a], P[3 * a + 1], P[3 * a + 2]);
  #pragma ignore warning(perf)
  float3 pb3 = v3(P[3 * b], P[3 * b + 1], P[3 * b + 2]);
  #pragma ignore warning(perf)
  float3 pc = v3(P[3 * c], P[3 * c + 1], P[3 * c + 2]);
  float3 dv = v3(0, 0, 0);
  if (Pb != NULL) {
    #pragma ignore warning(perf)
    float3 qa = v3(Pb[3 * a], Pb[3 * a + 1], Pb[3 * a + 2]) - pa;
    #pragma ignore warning(perf)
    float3 qb = v3(Pb[3 * b], Pb[3 * b + 1], Pb[3 * b + 2]) - pb3;
    #pragma ignore warning(perf)
    float3 qc = v3(Pb[3 * c], Pb[3 * c + 1], Pb[3 * c + 2]) - pc;
    dv = qa * w + qb * u + qc * v; pa = pa + qa * time; pb3 = pb3 + qb * time; pc = pc + qc * time;
  }
  float3 po = pa * w + pb3 * u + pc * v; h.po = po;
  h.p = v3(m[0] * po.x + m[1] * po.y + m[2] * po.z + m[3], m[4] * po.x + m[5] * po.y + m[6] * po.z + m[7], m[8] * po.x + m[9] * po.y + m[10] * po.z + m[11]);
  h.vel = v3(dm[0] * po.x + dm[1] * po.y + dm[2] * po.z + dm[3] + m[0] * dv.x + m[1] * dv.y + m[2] * dv.z, dm[4] * po.x + dm[5] * po.y + dm[6] * po.z + dm[7] + m[4] * dv.x + m[5] * dv.y + m[6] * dv.z, dm[8] * po.x + dm[9] * po.y + dm[10] * po.z + dm[11] + m[8] * dv.x + m[9] * dv.y + m[10] * dv.z);
  float3 r0 = v3(m[0], m[1], m[2]), r1 = v3(m[4], m[5], m[6]), r2 = v3(m[8], m[9], m[10]);
  float3 e1o = pb3 - pa, e2o = pc - pa; float3 e1 = v3(dot(r0, e1o), dot(r1, e1o), dot(r2, e1o)), e2 = v3(dot(r0, e2o), dot(r1, e2o), dot(r2, e2o));
  float3 g = cross(e1, e2); float ga = len(g); h.ng = g * (1 / max(ga, 1e-20f));
  float3 n = h.ng;
  if (Nn != NULL) {
    #pragma ignore warning(perf)
    float3 no = v3(Nn[3 * a] * w + Nn[3 * b] * u + Nn[3 * c] * v, Nn[3 * a + 1] * w + Nn[3 * b + 1] * u + Nn[3 * c + 1] * v, Nn[3 * a + 2] * w + Nn[3 * b + 2] * u + Nn[3 * c + 2] * v);
    float3 q = v3(dot(cross(r1, r2), no), dot(cross(r2, r0), no), dot(cross(r0, r1), no)); float det = dot(r0, cross(r1, r2)); if (det < 0) q = -1 * q;
    float ql = dot(q, q); if (ql > 1e-20f) n = q * rsqrt(ql); if (dot(n, h.ng) < 0) h.ng = -1 * h.ng;
  }
  h.n = n; h.uv = v2(po.x, po.y); h.tu = norm(e1); h.tv = cross(n, h.tu); float uva = 1;
  if (U != NULL) {
    #pragma ignore warning(perf)
    float ua = U[2 * a], va = U[2 * a + 1], ub = U[2 * b], vb = U[2 * b + 1], uc = U[2 * c], vc = U[2 * c + 1];
    h.uv = v2(ua * w + ub * u + uc * v, va * w + vb * u + vc * v);
    float du1 = ub - ua, dv1 = vb - va, du2 = uc - ua, dv2 = vc - va, dt = du1 * dv2 - du2 * dv1; uva = abs(dt);
    if (uva > 1e-14f) { float id = 1 / dt; h.tu = (e1 * dv2 - e2 * dv1) * id; h.tv = (e2 * du1 - e1 * du2) * id; } else { h.tu = h.tu * 1.0f; }
  } else uva = ga;
  h.lod = 0.5f * log2(max(uva, 1e-20f) / max(ga, 1e-20f)) + log2(max(cone, 1e-9f) / max(abs(dot(h.ng, rd)), 0.15f));
  h.col = v3(1, 1, 1); h.alpha = 1;
  if (C != NULL) {
    #pragma ignore warning(perf)
    unsigned int ca = C[a], cb = C[b], cc = C[c]; uniform float k = 1.0f / 255;
    float3 q = v3(k * ((float)(int)(ca & 255) * w + (float)(int)(cb & 255) * u + (float)(int)(cc & 255) * v), k * ((float)(int)((ca >> 8) & 255) * w + (float)(int)((cb >> 8) & 255) * u + (float)(int)((cc >> 8) & 255) * v), k * ((float)(int)((ca >> 16) & 255) * w + (float)(int)((cb >> 16) & 255) * u + (float)(int)((cc >> 16) & 255) * v));
    h.col = q * (q * (q * 0.305306011f + 0.682171111f) + 0.012522878f); h.alpha = k * ((float)(int)(ca >> 24) * w + (float)(int)(cb >> 24) * u + (float)(int)(cc >> 24) * v);
  }
  h.tint = v3(1, 1, 1); h.seed = u01(hash32((unsigned int)(ii * 7919 + ip) * 2654435761U));
  if (Ti != NULL) {
    #pragma ignore warning(perf)
    h.tint = v3(Ti[4 * ip], Ti[4 * ip + 1], Ti[4 * ip + 2]);
    #pragma ignore warning(perf)
    h.seed = Ti[4 * ip + 3];
  }
}

inline float3 hue_shift(float3 c, float a) { // rotate around grey axis
  float s, k; sincos(a, &s, &k); uniform float q = 0.57735f; float3 ax = v3(q, q, q); return max3(c * k + cross(ax, c) * s + ax * (dot(ax, c) * (1 - k)), 0.0f);
}
inline float3 spectrum(float x) { return v3(0.5f + 0.5f * cos(2 * PI * (x + 0.0f)), 0.5f + 0.5f * cos(2 * PI * (x + 0.33f)), 0.5f + 0.5f * cos(2 * PI * (x + 0.67f))); }

// ripples on water: slope of a sum of travelling noises, world xy
static float2 wave_slope(float2 q, uniform float scale, uniform float speed, uniform float tm, float fade) {
  float2 s = {0, 0}; uniform float a = 1, f = 1 / scale; uniform float dx = 1, dy = 0.3f;
  for (uniform int i = 0; i < 4; i++) {
    float4 n = noised(v3(q.x * f + dx * tm * speed * f * 0.6f, q.y * f * 0.8f + dy * tm * speed * f * 0.6f, tm * speed * 0.35f * sqrt(f) + i * 7.7f));
    s.x += a * n.x; s.y += a * n.y; a *= 0.62f * 1.0f; f *= 1.93f; uniform float t0 = dx; dx = -0.7f * dy + 0.5f; dy = t0 * 0.8f;
  }
  return s * fade;
}

static void shade_point(const uniform Globals * uniform G, const HitI &h, float3 rd, float dist, Rng &rng, Surf &s, float &glass, float &ior, int &thin, float3 &absorb, int &flags, float &alpha, int &light) {
  float3 wo = -1 * rd; bool back = dot(h.ng, rd) > 0;
  float3 n = back ? -1 * h.n : h.n, ng = back ? -1 * h.ng : h.ng;
  float lj = u01(hcomb(rng.seed, rng.idx * 31 + 77));
  alpha = 1; glass = 0; thin = 0; flags = 0; light = -1; ior = 1.5f; absorb = v3(0, 0, 0);
  foreach_unique (mi in h.mat) {
    const uniform Mat * uniform M = &G->mat[mi];
    float2 uv = h.uv; float3 tu = h.tu, tv = h.tv; float lod = h.lod + lj; float3 po = h.po;
    if (M->proj == 1) { // box projection in object space, projS = metres per tile
      float3 an = abs3(h.ng); uniform float ip = 1 / M->projS; bool X = an.x > an.y && an.x > an.z, Y = !X && an.y > an.z;
      uv = X ? v2(po.y, po.z) : (Y ? v2(po.x, po.z) : v2(po.x, po.y)); uv = uv * ip; lod = log2(max(exp2(h.lod), 1e-12f)) * 0 + log2(max(dist * G->pixAng, 1e-9f) * ip) + lj;
      tu = X ? v3(0, M->projS, 0) : v3(M->projS, 0, 0); tv = X ? v3(0, 0, M->projS) : (Y ? v3(0, 0, M->projS) : v3(0, M->projS, 0));
    } else if (M->proj == 2) { // world xy
      uniform float ip = 1 / M->projS; uv = v2(h.p.x, h.p.y) * ip; lod = log2(max(dist * G->pixAng, 1e-9f) * ip) + lj; tu = v3(M->projS, 0, 0); tv = v3(0, M->projS, 0);
    }
    if (M->uvRot != 0) { uniform float cr = cos(M->uvRot), sr = sin(M->uvRot); uv = v2(uv.x * cr - uv.y * sr, uv.x * sr + uv.y * cr); float3 a = tu * cr - tv * sr; tv = tu * sr + tv * cr; tu = a; }
    uv = v2(uv.x * M->uvSx + M->uvOx, uv.y * M->uvSy + M->uvOy); lod += 0.5f * log2(max(abs(M->uvSx * M->uvSy), 1e-12f));
    tu = tu * (1 / M->uvSx); tv = tv * (1 / M->uvSy);
    float3 base = ld3v(M->base); float rough = M->rough, metal = M->metal, trans = M->trans; float3 em = ld3v(M->emit); float al = 1;
    if (M->tBase >= 0) { float4 q = tex1(&G->tex[M->tBase], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tBase].w * G->tex[M->tBase].h)); base = base * v3(q.x, q.y, q.z); if (M->tAlpha == -2) al = q.w; }
    if (M->tRough >= 0) { float4 q = tex1(&G->tex[M->tRough], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tRough].w * G->tex[M->tRough].h)); rough = rough * q.y; }
    if (M->tMetal >= 0) { float4 q = tex1(&G->tex[M->tMetal], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tMetal].w * G->tex[M->tMetal].h)); metal = metal * q.y; }
    if (M->tTrans >= 0) { float4 q = tex1(&G->tex[M->tTrans], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tTrans].w * G->tex[M->tTrans].h)); trans = trans * q.y; }
    if (M->tAlpha >= 0) { float4 q = tex1(&G->tex[M->tAlpha], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tAlpha].w * G->tex[M->tAlpha].h)); al = q.y; }
    if (M->tEmit >= 0) { float4 q = tex1(&G->tex[M->tEmit], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tEmit].w * G->tex[M->tEmit].h)); em = em * v3(q.x, q.y, q.z); }
    if (M->flags & MF_VCOL) base = base * h.col;
    if (M->flags & MF_EMITV) em = em * h.col;
    if (M->flags & MF_FLAT) n = ng;
    if (M->flags & MF_BACKDARK) { if (back) { base = v3(0, 0, 0); em = v3(0, 0, 0); } }
    base = base * h.tint;
    if (M->hueVar != 0 || M->valVar != 0 || M->satVar != 0) {
      unsigned int hs = hash32((unsigned int)(h.seed * 16777216.0f) + 11); float a = u01(hs) * 2 - 1, b = u01(hash32(hs)) * 2 - 1, c = u01(hash32(hs + 5)) * 2 - 1;
      if (M->hueVar != 0) base = hue_shift(base, a * M->hueVar); if (M->satVar != 0) base = max3(mix3(v3(1, 1, 1) * lum(base), base, 1 + c * M->satVar), 0.0f); base = base * (1 + b * M->valVar);
    }
    if (M->nAmt != 0 || M->roughVar != 0) { float4 q = fbmd(po * M->nScale, 4); base = base * max(0.0f, 1 + M->nAmt * q.w * 1.6f); rough = clamp(rough + M->roughVar * q.w, 0.02f, 1.0f); }
    if (M->tNormal >= 0) {
      float4 q = tex1(&G->tex[M->tNormal], uv.x, uv.y, lod + 0.5f * log2((uniform float)G->tex[M->tNormal].w * G->tex[M->tNormal].h)); float3 t = norm(tu - n * dot(n, tu)), b = norm(tv - n * dot(n, tv));
      n = norm(t * ((q.x * 2 - 1) * M->bumpAmt) + b * ((q.y * 2 - 1) * M->bumpAmt) + n * max(q.z * 2 - 1, 0.05f));
    }
    if (M->tBump >= 0) { // height texture, bumpAmt = height of white in metres (object scale is ignored)
      const uniform Tex * uniform T = &G->tex[M->tBump]; float lb = max(lod + 0.5f * log2((uniform float)T->w * T->h), 0.0f); float e = exp2(lb); float eu = e / T->w, ev = e / T->h;
      float c0 = tex1(T, uv.x, uv.y, lb).y, c1 = tex1(T, uv.x + eu, uv.y, lb).y, c2 = tex1(T, uv.x, uv.y + ev, lb).y;
      float gu = (c1 - c0) / eu * M->bumpAmt, gv = (c2 - c0) / ev * M->bumpAmt; float lu = dot(tu, tu), lv = dot(tv, tv);
      float3 gr = tu * (gu / max(lu, 1e-16f)) + tv * (gv / max(lv, 1e-16f)); gr = gr - n * dot(n, gr); float gl = len(gr); gr = gr * (min(gl, 2.0f) / max(gl, 1e-8f)); n = norm(n - gr);
    }
    if (M->nbAmt != 0) { float px = dist * G->pixAng * M->nbScale; float fd = 1 / (1 + 4 * px * px); float4 q = fbmd(po * M->nbScale, 3); float3 gr = v3(q.x, q.y, q.z) * (M->nbAmt * fd); gr = gr - n * dot(n, gr); n = norm(n - gr); }
    if (M->kind == 1) { // water: p0 scale m, p1 slope, p2 speed, p3 near-calm
      float fd = 1 / (1 + dist * G->pixAng / (0.5f * M->p[0])); float2 sl = wave_slope(v2(h.p.x, h.p.y), M->p[0], M->p[2], G->time, fd); float am = M->p[1]; if (M->flags & MF_VCOL) am = am * (0.25f + 0.75f * h.alpha);
      n = norm(v3(-sl.x * am, -sl.y * am, 1)); if (rd.z > 0) n = -1 * n; rough = rough + 0.25f * M->p[1] * (1 - fd);
    }
    float3 F0 = mix3(v3(1, 1, 1) * (0.08f * M->spec), base, metal);
    if (M->irid > 0) { // thin film tint
      float c = sat(dot(n, wo)); float4 q = noised(po * M->iridScale); float3 sp = spectrum(1.6f * c + 0.35f * q.w + h.seed * 0.0f + M->p[8]); F0 = F0 + (sp * M->irid) * (0.25f + 0.75f * F0.y + 0.1f); base = mix3(base, base * (0.35f + 1.3f * sp), M->irid * 0.8f);
    }
    s.base = base; s.F0 = F0; s.rough = max(rough, 0.02f); s.metal = metal; s.trans = trans; s.coat = M->coat; s.coatRough = max(M->coatRough, 0.02f); s.sheen = M->sheen; s.emit = em;
    alpha = al; glass = M->glass; ior = M->ior; thin = M->thin; absorb = ld3v(M->absorb); flags = M->flags; light = M->light;
  }
  // keep the shading normal on the viewer's side
  float nv = dot(n, wo); if (nv < 0.02f) n = norm(n + wo * (0.02f - nv + 0.01f));
  if (dot(n, ng) < 0.0f) { n = norm(n - ng * (dot(n, ng) - 0.02f)); }
  s.p = h.p; s.n = n; s.ng = ng;
}

inline float3 offs(float3 p, float3 ng, float3 w) { float e = 1e-4f * max(1.0f, 0.15f * maxc(abs3(p))); return p + ng * (dot(ng, w) > 0 ? e : -e); }

static float3 visible(const uniform Globals * uniform G, float3 p, float3 ng, float3 wi, float dist, float time) {
  float3 o = offs(p, ng, wi); float3 v = v3(1, 1, 1);
  if (!G->hasCut) {
    RTCRay r; r.org_x = o.x; r.org_y = o.y; r.org_z = o.z; r.dir_x = wi.x; r.dir_y = wi.y; r.dir_z = wi.z; r.tnear = 1e-5f; r.tfar = dist * 0.9995f - 2e-4f; r.time = time; r.mask = 4; r.id = 0; r.flags = 0;
    uniform RTCOccludedArguments a; rtcInitOccludedArguments(&a); rtcOccludedV(G->scene, &r, &a); v = r.tfar < 0 ? v3(0, 0, 0) : v;
  } else {
    RTCRayHit rh; set_ray(rh, o, wi, 1e-5f, dist * 0.9995f - 2e-4f, time, 4); uniform RTCIntersectArguments a; rtcInitIntersectArguments(&a);
    float left = rh.ray.tfar; bool go = true;
    for (uniform int k = 0; k < 6; k++) {
      if (!go) break; rtcIntersectV(G->scene, &rh, &a); if (rh.hit.geomID == -1) { go = false; break; }
      HitI h; fetch_hit(G, rh, wi, time, 1e-4f, h); float al = 1;
      foreach_unique (m in h.mat) { const uniform Mat * uniform M = &G->mat[m]; if (M->tAlpha == -2) { float4 q = tex1(&G->tex[M->tBase], h.uv.x * M->uvSx, h.uv.y * M->uvSy, 0); al = q.w; } else if (M->tAlpha >= 0) { float4 q = tex1(&G->tex[M->tAlpha], h.uv.x * M->uvSx, h.uv.y * M->uvSy, 0); al = q.y; } }
      if (al > 0.5f) { v = v3(0, 0, 0); go = false; break; }
      float t = rh.ray.tfar; rh.ray.tnear = t * 1.0001f + 1e-4f; rh.ray.tfar = left; rh.hit.geomID = -1; rh.hit.instID[0] = -1;
    }
    if (go) v = v3(0, 0, 0);
  }
  return v;
}

// ---------------------------------------------------------------- fog
inline float fog_tau(const uniform Globals * uniform G, float oz, float dz, float t) {
  float a = G->fogD * exp(clamp(-(oz - G->fogZ0) / G->fogH, -30.0f, 6.0f)); float k = dz / G->fogH; float x = k * t; return abs(x) > 1e-3f ? a * (1 - exp(-clamp(x, -30.0f, 30.0f))) / k : a * t;
}
inline float hg(float c, uniform float g) { float d = 1 + g * g - 2 * g * c; return (1 - g * g) * INV_PI * 0.25f / max(d * sqrt(d), 1e-4f); }
static float fog(const uniform Globals * uniform G, float3 o, float3 d, float t, float time, bool shadow, Rng &rng, float3 &Ls) {
  t = min(t, G->fogMax); float tau = fog_tau(G, o.z, d.z, t); float Tr = sexp(-min(tau, 50.0f)); float2 u = rnd2(rng); float a = -log(1 - u.x * (1 - Tr)); // optical depth of the sample
  float A = G->fogD * exp(clamp(-(o.z - G->fogZ0) / G->fogH, -30.0f, 6.0f)), k = d.z / G->fogH; float ts;
  if (abs(k * t) > 1e-3f) ts = -log(max(1 - a * k / A, 1e-20f)) / k; else ts = a / A; ts = clamp(ts, 0.0f, t);
  float3 L = ld3v(G->fogCol);
  if (G->sunOn) { float3 sd = ld3v(G->sunDir); float v = 1; if (shadow) { float3 p = o + d * ts; v = visible(G, p, sd, sd, 1e5f, time).x; } L = L + ld3v(G->fogSun) * (v * (hg(dot(d, sd), G->fogG) * 0.75f + 0.25f * hg(dot(d, sd), 0.2f))); }
  Ls = L * (1 - Tr); return Tr;
}

// ---------------------------------------------------------------- black hole
static float4 disc_colour(const uniform Hole * uniform H, float3 q, float3 vdir) { // rgb emission, a opacity. q: point in the disc plane from the centre, vdir: where the ray is going
  // the disc is made of what was in the cup: threads of cream in coffee, wound up. H->seed is how cold it is: 0 = burning gold, 1 = coffee and cream lit by the lamp
  float3 ax = ld3v(H->ax), ex = ld3v(H->ex), ey = cross(ax, ex); float x = dot(q, ex), y = dot(q, ey), r = sqrt(x * x + y * y); float4 o = {0, 0, 0, 0};
  if (r > H->rin * 0.86f && r < H->rout * 1.15f) {
    uniform float heat = 1 - H->seed, span = 1.0f / log(H->rout / H->rin), P = 8.0f; float lr = log(r / H->rin), u = lr * span, ang = atan2(y, x), om = pow(H->rin / r, 1.5f);
    // slow, wide arms that turn as one piece, and bend everything finer
    float ab = ang - 0.16f * H->phase + 0.8f * H->swirl * lr; float4 nb = fbmd(v3(cos(ab) * 0.9f, sin(ab) * 0.9f, lr * 1.5f + 3.1f), 2); float lw = lr + 0.075f * nb.w;
    // threads. two generations of the pattern take turns, so that shear never grinds them to dust
    float md = 0, fi = 0, sr = 0, sa = 0; uniform float wn = 0;
    for (uniform int j = 0; j < 2; j++) {
      uniform float g = H->phase / P + 0.5f * j, gi = floor(g), gf = g - gi, w = 1 - abs(2 * gf - 1), sd = gi * 5.3f + j * 2.6f; wn += w * w;
      float a = ang - om * gf * P + H->swirl * lr; float ca = cos(a), sn = sin(a);
      float4 m = fbmd(v3(ca * 1.25f, sn * 1.25f, lw * 7.0f * H->grain + sd), 4); md += w * m.w; sr += w * m.z; sa += w * (ca * m.y - sn * m.x);
      float4 f = fbmd(v3(ca * 1.9f + m.w * 0.35f, sn * 1.9f, lw * 27.0f * H->grain + sd + 9.0f), 3); fi += w * f.w;
    }
    uniform float nrm = 1.0f / sqrt(wn); md *= nrm; fi *= nrm; sr *= nrm; sa *= nrm;
    float th = 1 - min(abs(fi) * 2.6f, 1.0f); th = th * th * th;                       // hair fine bright lines
    float body = 0.5f + 0.62f * md + 0.34f * nb.w, d = sat(body + 0.22f * fi);         // how much stuff
    float rim = smooth(0.90f, 1.03f, r / H->rin), out = 1 - smooth(0.42f, 1.0f, u - 0.40f * md - 0.30f * nb.w);
    float op = sat(rim * out * (0.30f + 1.05f * d + 0.25f * th));
    // cold: coffee and cream with wet light from the lamp
    float cr = smooth(0.36f, 0.68f, body + 0.10f * fi); float3 cof = mix3(mix3(v3(0.034f, 0.0105f, 0.0032f), v3(0.30f, 0.140f, 0.050f), smooth(0.0f, 0.55f, cr)), v3(0.78f, 0.60f, 0.38f), smooth(0.45f, 1.0f, cr));
    float ir = 1 / r; float3 er = (ex * x + ey * y) * ir, et = cross(ax, er); float3 n = norm(ax - er * (0.055f * sr) - et * (0.055f * sa)); float3 ld = norm(v3(0.50f, 0.10f, 0.26f)), hv = norm(ld - vdir);
    float df = sat(dot(n, ld)) + 0.10f, sp = sexp(90.0f * log(max(sat(abs(dot(n, hv))), 1e-3f))); float3 cold = cof * v3(0.40f, 0.245f, 0.125f) * df + v3(1.0f, 0.62f, 0.31f) * (0.55f * sp);
    // hot: temperature falls outwards, thick threads are hotter, thin dark lanes between them
    float tp = 1.0f - 0.95f * u + 0.30f * md + 0.14f * th + 0.12f * nb.w; float3 fc = mix3(mix3(ld3v(H->cool), ld3v(H->warm), smooth(0.10f, 0.62f, tp)), ld3v(H->hot), smooth(0.80f, 1.25f, tp));
    float I = H->gain * pow(H->rin / r, 2.2f) * (0.04f + 1.15f * d * d * d + 0.9f * th * d * d); float3 fire = fc * I;
    float3 vel = et; float beta = 0.42f * sqrt(H->rin / r) * H->dopp, dop = 1 / max(1 + beta * dot(vel, vdir), 0.3f); fire = fire * (dop * dop * dop);
    float hl = smooth(0.0f, 1.0f, heat * 1.9f - 0.9f * u + 0.25f * md * heat); float3 c = mix3(cold, fire + cold * 0.15f, hl);
    op = sat(op * H->opac); o.x = c.x * op; o.y = c.y * op; o.z = c.z * op; o.w = op;
  }
  return o;
}
// marches a bent ray. returns true when something solid was hit (rh filled); T, L updated by the disc
static int bend(const uniform Globals * uniform G, float3 &o, float3 &d, float time, RTCRayHit &rh, float3 &T, float3 &L, float &travelled) {
  const uniform Hole * uniform H = &G->hole; float3 c = ld3v(H->c), ax = ld3v(H->ax); uniform float rs = H->rs, R = H->reach; int res = 0; // 0 escaped, 1 hit, 2 swallowed
  uniform RTCIntersectArguments ar; rtcInitIntersectArguments(&ar); ar.flags = RTC_RAY_QUERY_FLAG_COHERENT; travelled = 0;
  float3 x = o - c, v = d; float b = dot(x, v), q = dot(x, x) - b * b; float r2 = dot(x, x); bool near = q < R * R && (b < 0 || r2 < R * R); bool live = near;
  if (near && r2 > R * R) { // straight run up to the sphere of influence
    float te = -b - sqrt(max(R * R - q, 0.0f)); set_ray(rh, o, v, 1e-4f, te, time, 1); rtcIntersectV(G->scene, &rh, &ar);
    if (rh.hit.geomID != -1) { res = 1; live = false; } else { x = x + v * te; travelled += te; }
  }
  if (live) {
    float3 hv = cross(x, v); float h2 = dot(hv, hv);
    for (uniform int k = 0; k < 260; k++) {
      if (!live) break;
      float r = len(x); if (r < rs * 1.005f) { res = 2; live = false; break; }
      float st = clamp((r - rs * 0.8f) * 0.16f, rs * 0.02f, R * 0.12f); float zc = abs(dot(x, ax)); if (r < H->rout * 1.1f) st = min(st, max(zc * 0.7f, H->rin * 0.05f));
      float fd = smooth(R, R * 0.55f, r); float ir = 1 / r, r5 = ir * ir * ir * ir * ir; float3 a0 = x * (-1.5f * rs * h2 * r5 * fd); float3 vm = v + a0 * (st * 0.5f), xm = x + v * (st * 0.5f); float rm = len(xm); float im = 1 / rm; float3 am = xm * (-1.5f * rs * h2 * im * im * im * im * im * fd);
      float3 nx = x + vm * st, nv = v + am * st; float3 sg = nx - x; float sl = len(sg); float3 sd = sg * (1 / max(sl, 1e-12f));
      float z0 = dot(x, ax), z1 = dot(nx, ax); float tc = 2; if (z0 * z1 <= 0 && H->gain > 0) tc = z0 / (z0 - z1 + 1e-12f);
      set_ray(rh, x + c, sd, 0, sl, time, 1); rtcIntersectV(G->scene, &rh, &ar); bool hit = rh.hit.geomID != -1; float th = hit ? rh.ray.tfar / sl : 2.0f;
      if (tc < 1.0f && tc < th) { float3 qd = x + sg * tc; float4 dc = disc_colour(H, qd, sd); L = L + T * v3(dc.x, dc.y, dc.z); T = T * (1 - dc.w); }
      if (hit) { res = 1; live = false; d = sd; break; }
      travelled += sl; x = nx; v = nv; if (dot(x, x) > R * R * 1.0001f && dot(x, v) > 0) { live = false; break; }
      if (maxc(T) < 0.004f) { res = 2; live = false; break; }
    }
    if (res != 1) d = norm(v); if (live) res = 2;
  }
  if (res == 0) { o = x + c; d = norm(v); set_ray(rh, o, d, near ? 0.0f : 1e-4f, 1e30f, time, 1); rtcIntersectV(G->scene, &rh, &ar); if (rh.hit.geomID != -1) res = 1; }
  return res;
}

// ---------------------------------------------------------------- path
inline float2 project(const uniform float o[3], const uniform float x[3], const uniform float y[3], const uniform float z[3], float3 p) {
  float3 d = p - ld3v(o); float3 X = ld3v(x), Y = ld3v(y), Z = ld3v(z); float w = max(dot(d, Z), 1e-5f); return v2(dot(d, X) / dot(X, X) / w, dot(d, Y) / dot(Y, Y) / w);
}
static void trace(const uniform Globals * uniform G, int px, int py, Rng &rng, float3 &Lo, float3 &Ao, float3 &No, float &zo, float2 &mv, float &ido) {
  const uniform Cam * uniform C = &G->cam; float2 j = rnd2(rng), l = rnd2(rng), tm = rnd2(rng); float time = tm.x;
  float jx = j.x < 0.5f ? sqrt(2 * j.x) - 1 : 1 - sqrt(2 - 2 * j.x), jy = j.y < 0.5f ? sqrt(2 * j.y) - 1 : 1 - sqrt(2 - 2 * j.y); jx *= 0.8f; jy *= 0.8f;
  float3 o = mix3(ld3v(C->o0), ld3v(C->o1), time), cx = mix3(ld3v(C->x0), ld3v(C->x1), time), cy = mix3(ld3v(C->y0), ld3v(C->y1), time), cz = mix3(ld3v(C->z0), ld3v(C->z1), time);
  float sx = 2 * (px + 0.5f + jx) / G->w - 1, sy = 1 - 2 * (py + 0.5f + jy) / G->h; float3 d;
  if (C->pano) { float ph = (sx) * PI, th = (1 - sy) * 0.5f * PI; float3 X = norm(cx), Y = norm(cy); d = norm(cz * (cos(ph) * sin(th)) + X * (sin(ph) * sin(th)) + Y * cos(th)); }
  else {
    d = cz + cx * sx + cy * sy; float fo = C->focus0 + (C->focus1 - C->focus0) * time;
    if (C->aperture > 0) {
      float r = sqrt(l.x), a = 2 * PI * l.y; if (C->blades > 2) { uniform float k = 2 * PI / C->blades; float m = a - k * floor(a / k) - 0.5f * k; r = r * (0.35f + 0.65f * cos(0.5f * k) / cos(m)); a += C->bladeRot; }
      float3 fp = o + d * fo; o = o + (norm(cx) * (r * cos(a) * C->squeeze) + norm(cy) * (r * sin(a))) * C->aperture; d = fp - o;
    }
    d = norm(d);
  }
  float3 T = v3(1, 1, 1), L = v3(0, 0, 0), ab = v3(0, 0, 0); float pdfB = 0; float pathLen = 0, spread = G->pixAng; bool aov = false, seen = G->mask <= 0 || G->dropIn != 0; int nd = 0;
  float3 pp = o, pn = d; float psum = 1, ptr = 0; float pEnv = 1; Ao = v3(0, 0, 0); No = v3(0, 0, 0); zo = 1e6f; mv = v2(0, 0); ido = -1; float3 aT = v3(1, 1, 1); bool first = true; bool dead = false;
  for (uniform int b = 0; b < G->maxIter; b++) {
    if (dead) break;
    RTCRayHit rh; float seg = 0; int st = 0; bool hit;
    if (b == 0 && G->holeOn) { st = bend(G, o, d, time, rh, T, L, seg); hit = st == 1; if (st == 2) { Ao = v3(0, 0, 0); dead = true; break; } }
    else { uniform RTCIntersectArguments a; rtcInitIntersectArguments(&a); a.flags = b == 0 ? RTC_RAY_QUERY_FLAG_COHERENT : RTC_RAY_QUERY_FLAG_INCOHERENT; set_ray(rh, o, d, 1e-5f, 1e30f, time, b == 0 ? 1 : 2); rtcIntersectV(G->scene, &rh, &a); hit = rh.hit.geomID != -1; }
    float t = hit ? rh.ray.tfar : 1e6f; bool spec = pdfB <= 0;
    if (badf(d.x + d.y + d.z) || badf(o.x + o.y + o.z) || badf(T.x + T.y + T.z)) { dead = true; break; }
    // haze in a room: one light, equiangular
    if (G->haze > 0 && b == 0 && G->nlight > 0 && seen) {
      float2 u = rnd2(rng), u2 = rnd2(rng); float tt = min(t, 30.0f); float ws = 0, pw = 0; int pick = 0; float r0 = u2.x; float3 mid = o + d * min(tt * 0.5f, 1.0f);
      for (uniform int i = 0; i < G->nlight; i++) { float w = light_w(&G->light[i], mid, norm(ld3v(G->light[i].c) - mid), 0); ws += w; float pr = w / max(ws, 1e-20f); if (r0 < pr) { pick = i; pw = w; r0 = r0 / max(pr, 1e-9f); } else r0 = (r0 - pr) / max(1 - pr, 1e-9f); }
      float3 Lh = v3(0, 0, 0);
      foreach_unique (i in pick) { const uniform Light * uniform q = &G->light[i]; float dl = dot(ld3v(q->c) - o, d); float D = max(len(o + d * dl - ld3v(q->c)), 0.02f); float ta = atan(-dl / D), tb = atan((tt - dl) / D); float tq = D * tan(ta + (tb - ta) * u.x); float pe = D / max((tb - ta) * (D * D + tq * tq), 1e-9f); float ts = clamp(dl + tq, 0.0f, tt);
        float3 wi, x = o + d * ts; float ds, pl; float3 Li = light_sample(q, x, v2(u.y, u2.y), wi, ds, pl); if (pl > 0) { float3 vz = visible(G, x, wi, wi, ds, time); Lh = Li * vz * (hg(dot(d, wi), 0.35f) * G->haze * sexp(-G->haze * (ts + ds)) / (pe * pl * max(pw / max(ws, 1e-20f), 1e-6f))); } }
      L = L + T * min3(Lh, G->clampI) * ld3v(G->hazeCol); if (hit) T = T * sexp(-G->haze * min(t, 30.0f));
    }
    if (G->fogD > 0 && seen) { float3 Ls; float Tr = fog(G, o, d, hit ? t + seg : 1e6f, time, b == 0 && G->fogG > -1, rng, Ls); L = L + T * Ls; if (hit) T = T * Tr; else T = T * Tr; }
    if (!hit) {
      if (seen) {
        float3 E = spec ? env_fetch(&G->envBg, d) : env_fetch(&G->envLit, d); if (!spec) { float pe = env_pdf(&G->envLit, d) * pEnv; E = E * (pdfB / (pdfB + pe)); }
        if (spec && G->sunOn && G->sunVis > 0) { float c = dot(d, ld3v(G->sunDir)); if (c > G->sunCos) E = E + ld3v(G->sunE) * G->sunVis; }
        float3 q = T * E; if (b > 0) q = min3(q, G->clampI); L = L + q; if (!aov) { Ao = min3(aT * E, 1.0f); aov = true; }
      } else { L = L + T * env_fetch(&G->envBg, d) * (1 - G->mask); }
      dead = true; break;
    }
    pathLen += t + seg; HitI h; fetch_hit(G, rh, d, time, pathLen * spread, h); Surf s; float glass, ior, alpha; int thin, fl, li; float3 abn; shade_point(G, h, d, pathLen, rng, s, glass, ior, thin, abn, fl, alpha, li);
    if (first) { zo = pathLen; ido = h.id; first = false; float3 p0 = h.p - h.vel * time; float2 a = project(C->o0, C->x0, C->y0, C->z0, p0), q = project(C->po, C->px, C->py, C->pz, p0 - h.vel * (1 / max(C->shutter, 0.05f))); mv = v2((q.x - a.x) * 0.5f * G->w, -(q.y - a.y) * 0.5f * G->h); }
    if (maxc(ab) > 0) T = T * exp3(ab * -t);
    if (alpha < 0.999f) { float2 u = rnd2(rng); if (u.x >= alpha) { o = h.p + d * (1e-4f * max(1.0f, t * 0.1f)); continue; } }
    if (fl & MF_DROP) seen = true;
    if (!seen) { T = T * (1 - G->mask); }
    // emission
    if (maxc(s.emit) > 0) {
      float w = 1; bool see = true; if (!spec) { if (fl & MF_CAMEMIT) see = false; if (li >= 0 && see) { float pl = 0; foreach_unique (i in li) { const uniform Light * uniform q = &G->light[i]; pl = light_pdf(q, pp, d, t) * light_w(q, pp, pn, ptr) / max(psum, 1e-20f); } w = pdfB / (pdfB + pl); } }
      if (see) { float3 q = T * s.emit * w; if (b > 0) q = min3(q, G->clampI); L = L + q; }
    }
    float3 wo = -1 * d;
    if (glass > 0.5f) {
      bool enter = dot(h.ng, d) < 0; float3 hn = s.n; float2 u = rnd2(rng), u2 = rnd2(rng);
      if (s.rough > 0.03f) { float3 tt, bb; basis(s.n, tt, bb); float3 wl = v3(dot(wo, tt), dot(wo, bb), max(dot(wo, s.n), 1e-3f)); float3 hh = vndf(wl, s.rough * s.rough, u); hn = norm(tt * hh.x + bb * hh.y + s.n * hh.z); }
      float c = clamp(dot(wo, hn), 0.0f, 1.0f), eta = (thin != 0 || enter) ? 1 / ior : ior; float k = 1 - eta * eta * (1 - c * c); float R = 1;
      if (k > 0) { float ct = sqrt(k); float a = eta * c, e = ct; float rs = (eta * c - ct) / (eta * c + ct), rp = (c - eta * ct) / (c + eta * ct); R = 0.5f * (rs * rs + rp * rp); }
      if (thin) { R = 2 * R / (1 + R); }
      if (u2.x < R) { d = norm(hn * (2 * c) - wo); if (dot(d, s.ng) < 0) d = norm(d - s.ng * (2 * dot(d, s.ng))); o = offs(h.p, s.ng, d); if (s.metal > 0) T = T * s.base; }
      else if (thin) { T = T * s.base; aT = aT * s.base; if (s.rough > 0.03f) { float3 r = hn * (2 * c) - wo; d = norm(r - s.n * (2 * dot(r, s.n))); } o = offs(h.p, s.ng, d); }
      else { float ct = sqrt(max(k, 0.0f)); d = norm(d * eta + hn * (eta * c - ct)); o = offs(h.p, s.ng, d); T = T * s.base; aT = aT * s.base; if (enter) ab = abn; else ab = v3(0, 0, 0); }
      pdfB = 0; spread += s.rough * 0.05f; continue;
    }
    if (!aov) { Ao = min3(aT * (s.base * (1 - s.metal) + s.F0 * (s.metal > 0.5f ? 1.0f : 0.5f)) + min3(s.emit, 1.0f), 1.0f); No = s.n; if (s.rough > 0.06f || s.metal < 0.5f) aov = true; }
    if (nd >= G->maxDiff) { L = L + T * s.base * ld3v(G->amb); dead = true; break; }
    surf_prep(s, wo);
    // direct light
    float3 nL = v3(0, 0, 0); uniform float am = max(G->minRough * G->minRough, 1e-4f);
    if (G->sunOn) {
      float2 u = rnd2(rng); float c = 1 - u.x * (1 - G->sunCos), sn = sqrt(max(0.0f, 1 - c * c)), ph = 2 * PI * u.y; float3 sd = ld3v(G->sunDir), tt, bb; basis(sd, tt, bb); float3 wi = norm(tt * (sn * cos(ph)) + bb * (sn * sin(ph)) + sd * c);
      float3 f; float pf; bsdf_eval(s, wo, wi, max(am, 0.004f), f, pf); if (maxc(f) > 1e-6f) { float3 vz = visible(G, h.p, s.ng, wi, 1e5f, time); nL = nL + f * vz * ld3v(G->sunE); }
    }
    float envW = G->nee2 ? lum(ld3v(G->envLit.avg)) * PI : 0.0f; psum = envW; ptr = s.trans; pp = h.p; pn = s.n; int pick = -1; float2 u = rnd2(rng), us = rnd2(rng); float r0 = u.x;
    for (uniform int i = 0; i < G->nlight; i++) { float w = light_w(&G->light[i], h.p, s.n, s.trans); psum += w; float pr = w / max(psum, 1e-20f); if (r0 < pr) { pick = i; r0 = r0 / max(pr, 1e-9f); } else r0 = (r0 - pr) / max(1 - pr, 1e-9f); }
    pEnv = envW / max(psum, 1e-20f);
    if (pick < 0) { if (G->nee2 != 0 && envW > 0) { float pe; float3 wi = env_sample(&G->envLit, us, pe); float3 f; float pf; bsdf_eval(s, wo, wi, 1e-4f, f, pf); if (maxc(f) > 1e-6f && pe > 0) { pe *= pEnv; float3 E = env_fetch(&G->envLit, wi); float3 vz = visible(G, h.p, s.ng, wi, 1e5f, time); nL = nL + min3(f * vz * E * (1 / (pe + pf)), G->clampD); } } }
    else {
      float3 wi = v3(0, 0, 1); float ds = 1, pl = 0; float3 Li = v3(0, 0, 0); float wq = 0;
      foreach_unique (i in pick) { const uniform Light * uniform q = &G->light[i]; Li = light_sample(q, h.p, us, wi, ds, pl); wq = light_w(q, h.p, s.n, s.trans); }
      if (pl > 0) { float3 f; float pf; bsdf_eval(s, wo, wi, 1e-4f, f, pf); if (maxc(f) > 1e-7f) { pl *= wq / max(psum, 1e-20f); float3 vz = visible(G, h.p, s.ng, wi, ds, time); nL = nL + min3(f * vz * Li * (1 / (pl + pf)), G->clampD); } }
    }
    { float3 q = T * nL; if (nd > 0) q = min3(q, G->clampI); L = L + q; }
    // next direction
    float2 v = rnd2(rng), w = rnd2(rng); float3 wi = bsdf_sample(s, wo, w.x, v); float3 f; float pf; bsdf_eval(s, wo, wi, 1e-4f, f, pf); if (pf <= 1e-9f || maxc(f) <= 0) { dead = true; break; }
    if (dot(wi, s.ng) * dot(wi, s.n) < 0) { dead = true; break; }
    T = T * f * (1 / pf); pdfB = pf; bool gl = w.x < s.pS + s.pC && s.rough < 0.2f; nd += 1; spread += gl ? s.rough * 0.3f : 0.15f;
    if (nd >= 1) { float q = nd > 1 ? clamp(maxc(T) * 1.3f, 0.12f, 1.0f) : clamp(maxc(T) * 3.5f, 0.4f, 1.0f); if (w.y > q) { dead = true; break; } T = T * (1 / q); }
    o = offs(h.p, s.ng, wi); d = wi;
  }
  if (!aov && maxc(Ao) <= 0) Ao = min3(L, 1.0f);
  Lo = L;
}

export void lume_tile(const uniform Globals * uniform G, uniform int x0, uniform int y0, uniform int x1, uniform int y1, uniform float * uniform rgb, uniform float * uniform alb, uniform float * uniform nrm, uniform float * uniform aux, uniform unsigned int mask) {
  g_mask = mask; uniform float is = 1.0f / G->spp; uniform int W = G->w;
  foreach_tiled (y = y0 ... y1, x = x0 ... x1) {
    float3 sL = v3(0, 0, 0), sA = v3(0, 0, 0), sN = v3(0, 0, 0); float sz = 0; float2 sm = v2(0, 0); float id0 = -1; unsigned int sd = hcomb((unsigned int)(y * 65536 + x), G->seed);
    for (uniform int k = 0; k < G->spp; k++) {
      Rng r; r.seed = sd; r.idx = k; r.dim = 0; float3 L, A, N; float z, id; float2 m; trace(G, x, y, r, L, A, N, z, m, id);
      bool bad = badf(L.x) || badf(L.y) || badf(L.z) || L.x < 0 || L.y < 0 || L.z < 0; if (bad) L = v3(0, 0, 0);
      L = min3(L, 400.0f); sL = sL + L; sA = sA + A; sN = sN + N; sz += 1 / max(z, 1e-3f); sm = sm + m; if (k == 0) id0 = id;
    }
    int i = y * W + x;
    #pragma ignore warning(perf)
    { rgb[3 * i] = sL.x * is; rgb[3 * i + 1] = sL.y * is; rgb[3 * i + 2] = sL.z * is; }
    #pragma ignore warning(perf)
    { alb[3 * i] = sA.x * is; alb[3 * i + 1] = sA.y * is; alb[3 * i + 2] = sA.z * is; }
    #pragma ignore warning(perf)
    { nrm[3 * i] = sN.x * is; nrm[3 * i + 1] = sN.y * is; nrm[3 * i + 2] = sN.z * is; }
    #pragma ignore warning(perf)
    { aux[4 * i] = 1 / max(sz * is, 1e-9f); aux[4 * i + 1] = sm.x * is; aux[4 * i + 2] = sm.y * is; aux[4 * i + 3] = id0; }
  }
}

export void lume_fbm(uniform int n, const uniform float * uniform p, uniform int oct, uniform float lac, uniform float gain, uniform float * uniform out) {
  foreach (i = 0 ... n) {
    #pragma ignore warning(perf)
    float3 q = v3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); float s = 0; uniform float a = 1, f = 1, t = 0;
    for (uniform int k = 0; k < oct; k++) { float4 r = noised(q * f + v3(17.3f * k, 9.1f * k, 4.7f * k)); s += a * r.w; t += a; a *= gain; f *= lac; }
    out[i] = s * 1.5f / t;
  }
}
export uniform int lume_size(uniform int k) { return k == 0 ? sizeof(uniform Mat) : k == 1 ? sizeof(uniform Light) : k == 2 ? sizeof(uniform Cam) : k == 3 ? sizeof(uniform Hole) : sizeof(uniform Globals); }
