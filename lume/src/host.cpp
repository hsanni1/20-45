// lume host: scene store, Embree set-up, threads, denoiser. Plain C API for ctypes.
#include "embree4/rtcore.h"
#include "OpenImageDenoise/oidn.h"
#include "shared.h"
#include <vector>
#include <thread>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <xmmintrin.h>
#include <pmmintrin.h>
extern "C" void lume_tile(const Globals*, int, int, int, int, float*, float*, float*, float*, unsigned);
struct PartD { std::vector<float> P, P1, N, UV; std::vector<u32> C, I; std::vector<u16> FM; RTCGeometry g = nullptr; int proto; };
struct ProtoD { RTCScene sc; int base, n; bool dirty = true; };
struct InstD { std::vector<float> X0, X1, T; RTCGeometry g; int proto; unsigned mask; unsigned id; bool on = true; bool two = false; };
struct EnvD { std::vector<float> d, cv, cu; };
struct Ctx {
  RTCDevice dev; RTCScene top; int threads; Globals G;
  std::vector<Tex> tex; std::vector<std::vector<u32>*> texd; std::vector<Mat> mat; std::vector<Part> part; std::vector<PartD*> partd;
  std::vector<ProtoD> proto; std::vector<Inst> inst; std::vector<InstD*> instd; std::vector<Light> light; EnvD bg, lit;
  OIDNDevice od = nullptr; OIDNFilter of = nullptr; int ow = 0, oh = 0, oq = -1; const float *oc = nullptr, *oa = nullptr, *on = nullptr; float* oo = nullptr;
};
static void err(void*, RTCError c, const char* s) { fprintf(stderr, "[lume] embree error %d: %s\n", (int)c, s); }
#define API extern "C" __attribute__((visibility("default")))
API void* lm_new(int threads) {
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  Ctx* c = new Ctx(); char b[64]; snprintf(b, 64, "threads=%d,set_affinity=0", threads); c->dev = rtcNewDevice(b); rtcSetDeviceErrorFunction(c->dev, err, nullptr);
  c->top = rtcNewScene(c->dev); rtcSetSceneFlags(c->top, RTC_SCENE_FLAG_NONE); c->threads = threads; memset(&c->G, 0, sizeof(Globals));
  Globals& g = c->G; g.maxDiff = 2; g.maxIter = 14; g.clampI = 12; g.clampD = 60; g.fogH = 100; g.fogG = 0.7f; g.fogMax = 5000; g.sunCos = 0.99996f; g.minRough = 0.05f; g.spp = 8; return c;
}
static void build_mips(Tex& t, std::vector<u32>& d) {
  int w = t.w, h = t.h, o = 0; t.levels = 0;
  while (true) {
    t.off[t.levels++] = o; if ((w == 1 && h == 1) || t.levels >= 15) break; int nw = std::max(1, w >> 1), nh = std::max(1, h >> 1), no = o + w * h;
    for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
      int x0 = std::min(2 * x, w - 1), x1 = std::min(2 * x + 1, w - 1), y0 = std::min(2 * y, h - 1), y1 = std::min(2 * y + 1, h - 1); u32 a = d[o + y0 * w + x0], b = d[o + y0 * w + x1], e = d[o + y1 * w + x0], f = d[o + y1 * w + x1], r = 0;
      for (int s = 0; s < 32; s += 8) r |= ((((a >> s) & 255) + ((b >> s) & 255) + ((e >> s) & 255) + ((f >> s) & 255) + 2) >> 2) << s; d[no + y * nw + x] = r; }
    o = no; w = nw; h = nh;
  }
}
API int lm_tex(void* p, const u8* px, int w, int h, int srgb) {
  Ctx* c = (Ctx*)p; Tex t; memset(&t, 0, sizeof t); t.w = w; t.h = h; t.srgb = srgb; auto* d = new std::vector<u32>((size_t)w * h * 4 / 3 + 4 * (w + h) + 64); memcpy(d->data(), px, (size_t)w * h * 4); build_mips(t, *d); t.d = d->data(); c->tex.push_back(t); c->texd.push_back(d); return (int)c->tex.size() - 1;
}
API void lm_tex_update(void* p, int id, const u8* px) { Ctx* c = (Ctx*)p; Tex& t = c->tex[id]; memcpy(c->texd[id]->data(), px, (size_t)t.w * t.h * 4); build_mips(t, *c->texd[id]); t.d = c->texd[id]->data(); }
API int lm_mat(void* p, const Mat* m) { Ctx* c = (Ctx*)p; c->mat.push_back(*m); return (int)c->mat.size() - 1; }
API void lm_mat_update(void* p, int id, const Mat* m) { ((Ctx*)p)->mat[id] = *m; }
API int lm_proto(void* p) { Ctx* c = (Ctx*)p; ProtoD d; d.sc = rtcNewScene(c->dev); d.base = (int)c->part.size(); d.n = 0; c->proto.push_back(d); return (int)c->proto.size() - 1; }
template <class T> static void cp(std::vector<T>& v, const T* s, size_t n, size_t pad = 4) { if (s) { v.resize(n + pad); memcpy(v.data(), s, n * sizeof(T)); } else v.clear(); }
template <class T> static T* dp(std::vector<T>& v) { return v.empty() ? nullptr : v.data(); }
static void fillpart(Ctx* c, int id) { PartD& d = *c->partd[id]; Part& q = c->part[id]; q.P = dp(d.P); q.P1 = dp(d.P1); q.N = dp(d.N); q.UV = dp(d.UV); q.C = dp(d.C); q.I = dp(d.I); q.FM = dp(d.FM); }
API int lm_part(void* p, int proto, int nv, const float* P, const float* P1, const float* N, const float* UV, const u32* C, int nf, const u32* I, const u16* FM, int mat, unsigned mask) {
  Ctx* c = (Ctx*)p; if (proto != (int)c->proto.size() - 1) { fprintf(stderr, "[lume] parts can only be added to the newest proto\n"); return -1; }
  auto* d = new PartD(); d->proto = proto; cp(d->P, P, nv * 3); cp(d->P1, P1, nv * 3); cp(d->N, N, nv * 3); cp(d->UV, UV, nv * 2); cp(d->C, C, nv); cp(d->I, I, nf * 3); cp(d->FM, FM, nf);
  Part q; memset(&q, 0, sizeof q); q.mat = mat; q.nv = nv; q.nf = nf; int id = (int)c->part.size(); c->part.push_back(q); c->partd.push_back(d); fillpart(c, id);
  RTCGeometry g = rtcNewGeometry(c->dev, RTC_GEOMETRY_TYPE_TRIANGLE); d->g = g; if (P1) rtcSetGeometryTimeStepCount(g, 2);
  rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, d->P.data(), 0, 12, nv); if (P1) rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 1, RTC_FORMAT_FLOAT3, d->P1.data(), 0, 12, nv);
  rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, d->I.data(), 0, 12, nf); rtcSetGeometryMask(g, mask); rtcCommitGeometry(g); rtcAttachGeometryByID(c->proto[proto].sc, g, id - c->proto[proto].base); c->proto[proto].n++; c->proto[proto].dirty = true; return id;
}
API void lm_part_update(void* p, int id, const float* P, const float* P1, const float* N, const float* UV) {
  Ctx* c = (Ctx*)p; PartD& d = *c->partd[id]; int nv = c->part[id].nv; if (P) memcpy(d.P.data(), P, nv * 12); if (P1 && !d.P1.empty()) memcpy(d.P1.data(), P1, nv * 12); if (N && !d.N.empty()) memcpy(d.N.data(), N, nv * 12); if (UV && !d.UV.empty()) memcpy(d.UV.data(), UV, nv * 8);
  if (P || P1) { rtcUpdateGeometryBuffer(d.g, RTC_BUFFER_TYPE_VERTEX, 0); if (!d.P1.empty()) rtcUpdateGeometryBuffer(d.g, RTC_BUFFER_TYPE_VERTEX, 1); rtcCommitGeometry(d.g); c->proto[d.proto].dirty = true; }
}
API void lm_part_mat(void* p, int id, int mat) { ((Ctx*)p)->part[id].mat = mat; }
API void lm_proto_commit(void* p, int id, int quality) {
  Ctx* c = (Ctx*)p; ProtoD& d = c->proto[id]; if (!d.dirty) return; rtcSetSceneBuildQuality(d.sc, quality == 2 ? RTC_BUILD_QUALITY_HIGH : quality == 1 ? RTC_BUILD_QUALITY_MEDIUM : RTC_BUILD_QUALITY_LOW); rtcSetSceneFlags(d.sc, quality == 0 ? RTC_SCENE_FLAG_DYNAMIC : RTC_SCENE_FLAG_NONE); rtcCommitScene(d.sc); d.dirty = false;
  for (auto* i : c->instd) if (i->proto == id) rtcCommitGeometry(i->g);
}
static void syncinst(Ctx* c, int id) { InstD& d = *c->instd[id]; Inst& q = c->inst[id]; q.X0 = dp(d.X0); q.X1 = d.two ? dp(d.X1) : nullptr; q.tint = dp(d.T); }
API int lm_inst(void* p, int proto, int n, const float* X0, const float* X1, const float* tint, unsigned mask) {
  Ctx* c = (Ctx*)p; auto* d = new InstD(); d->proto = proto; d->mask = mask; cp(d->X0, X0, n * 12); d->two = true; if (X1) cp(d->X1, X1, n * 12); else { cp(d->X1, X0, n * 12); d->two = false; } cp(d->T, tint, n * 4);
  RTCGeometry g = rtcNewGeometry(c->dev, RTC_GEOMETRY_TYPE_INSTANCE_ARRAY); d->g = g; rtcSetGeometryInstancedScene(g, c->proto[proto].sc); rtcSetGeometryTimeStepCount(g, d->two ? 2 : 1);
  rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_TRANSFORM, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, d->X0.data(), 0, 48, n); if (d->two) rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_TRANSFORM, 1, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, d->X1.data(), 0, 48, n);
  rtcSetGeometryMask(g, mask); rtcCommitGeometry(g); d->id = (unsigned)c->inst.size(); rtcAttachGeometryByID(c->top, g, d->id); Inst q; memset(&q, 0, sizeof q); q.partBase = c->proto[proto].base; q.n = n; c->inst.push_back(q); c->instd.push_back(d); syncinst(c, (int)d->id); return (int)d->id;
}
API void lm_inst_update(void* p, int id, int n, const float* X0, const float* X1, const float* tint) {
  Ctx* c = (Ctx*)p; InstD& d = *c->instd[id]; bool two = X1 != nullptr; bool resize = n != c->inst[id].n || two != d.two; cp(d.X0, X0, n * 12); if (two) cp(d.X1, X1, n * 12); if (tint) cp(d.T, tint, n * 4); d.two = two; c->inst[id].n = n; RTCGeometry g = d.g;
  if (resize) rtcSetGeometryTimeStepCount(g, two ? 2 : 1);
  rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_TRANSFORM, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, d.X0.data(), 0, 48, n); if (two) rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_TRANSFORM, 1, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, d.X1.data(), 0, 48, n);
  rtcCommitGeometry(g); syncinst(c, id);
}
API void lm_inst_mask(void* p, int id, unsigned mask) { Ctx* c = (Ctx*)p; InstD& d = *c->instd[id]; if (mask == d.mask) return; d.mask = mask; if (mask == 0) rtcDisableGeometry(d.g); else rtcEnableGeometry(d.g); rtcSetGeometryMask(d.g, mask); rtcCommitGeometry(d.g); }
API int lm_light(void* p, const Light* l) { Ctx* c = (Ctx*)p; c->light.push_back(*l); return (int)c->light.size() - 1; }
API void lm_light_update(void* p, int id, const Light* l) { ((Ctx*)p)->light[id] = *l; }
static void set_env(Env& e, EnvD& d, const float* px, int w, int h, float rot, float gain, int cw, int ch) {
  d.d.assign(px, px + (size_t)w * h * 3); e.w = w; e.h = h; e.rot = rot; e.gain = gain; e.cw = cw; e.ch = ch; d.cv.assign(ch + 1, 0); d.cu.assign((size_t)(cw + 1) * ch, 0); double tot = 0; double av[3] = {0, 0, 0}, sw = 0; std::vector<double> row(ch, 0);
  for (int y = 0; y < ch; y++) { double st = sin((y + 0.5) / ch * M_PI); int y0 = (int)((long)y * h / ch), y1 = std::max(y0 + 1, (int)((long)(y + 1) * h / ch)); double acc = 0; float* cu = &d.cu[(size_t)y * (cw + 1)];
    for (int x = 0; x < cw; x++) { int x0 = (int)((long)x * w / cw), x1 = std::max(x0 + 1, (int)((long)(x + 1) * w / cw)); double s = 0; int n = 0; for (int j = y0; j < std::min(y1, h); j++) for (int i = x0; i < std::min(x1, w); i++) { const float* q = px + 3 * ((size_t)j * w + i); s += 0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2]; n++; av[0] += q[0] * st; av[1] += q[1] * st; av[2] += q[2] * st; sw += st; } acc += s / std::max(n, 1) + 1e-6; cu[x + 1] = (float)acc; }
    for (int x = 1; x <= cw; x++) cu[x] = (float)(cu[x] / acc); row[y] = acc * st; tot += row[y]; }
  double a = 0; for (int y = 0; y < ch; y++) { a += row[y] / tot; d.cv[y + 1] = (float)a; } d.cv[ch] = 1.0f; for (int k = 0; k < 3; k++) e.avg[k] = (float)(av[k] / sw * gain); e.d = d.d.data(); e.cdfV = d.cv.data(); e.cdfU = d.cu.data(); e.total = (float)tot;
}
API void lm_env(void* p, int which, const float* px, int w, int h, float rot, float gain) { Ctx* c = (Ctx*)p; if (which & 1) set_env(c->G.envBg, c->bg, px, w, h, rot, gain, 64, 32); if (which & 2) set_env(c->G.envLit, c->lit, px, w, h, rot, gain, std::min(w, 256), std::min(h, 128)); }
API void lm_env_gain(void* p, int which, float rot, float gain) { Ctx* c = (Ctx*)p; for (int k = 0; k < 2; k++) if (which & (1 << k)) { Env& e = k ? c->G.envLit : c->G.envBg; float r = gain / std::max(e.gain, 1e-9f); for (int i = 0; i < 3; i++) e.avg[i] *= r; e.gain = gain; e.rot = rot; } }
API void lm_camera(void* p, const Cam* q) { ((Ctx*)p)->G.cam = *q; }
API void lm_hole(void* p, const Hole* q) { Ctx* c = (Ctx*)p; if (q) { c->G.hole = *q; c->G.holeOn = 1; } else c->G.holeOn = 0; }
API void lm_sun(void* p, int on, const float* dir, const float* E, float ang, float vis) { Globals& g = ((Ctx*)p)->G; g.sunOn = on; if (!on) return; float l = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]); for (int k = 0; k < 3; k++) { g.sunDir[k] = dir[k] / l; g.sunE[k] = E[k]; } g.sunCos = cosf(ang); g.sunVis = vis; }
API void lm_fog(void* p, float dens, float H, float z0, const float* col, const float* sun, float g_, float maxd) { Globals& g = ((Ctx*)p)->G; g.fogD = dens; g.fogH = H; g.fogZ0 = z0; for (int k = 0; k < 3; k++) { g.fogCol[k] = col[k]; g.fogSun[k] = sun[k]; } g.fogG = g_; g.fogMax = maxd; }
API void lm_haze(void* p, float d, const float* col) { Globals& g = ((Ctx*)p)->G; g.haze = d; for (int k = 0; k < 3; k++) g.hazeCol[k] = col[k]; }
API void lm_opts(void* p, int maxDiff, int maxIter, float clampI, float clampD, const float* amb, float mask, int dropIn, float time, float minRough, int hasCut, int envNee) { Globals& g = ((Ctx*)p)->G; g.maxDiff = maxDiff; g.maxIter = maxIter; g.clampI = clampI; g.clampD = clampD; for (int k = 0; k < 3; k++) g.amb[k] = amb[k]; g.mask = mask; g.dropIn = dropIn; g.time = time; g.minRough = minRough; g.hasCut = hasCut; g.nee2 = envNee; }
API void lm_commit(void* p, int fast) { Ctx* c = (Ctx*)p; for (size_t i = 0; i < c->proto.size(); i++) if (c->proto[i].dirty) lm_proto_commit(p, (int)i, 1); rtcSetSceneBuildQuality(c->top, fast ? RTC_BUILD_QUALITY_LOW : RTC_BUILD_QUALITY_MEDIUM); rtcCommitScene(c->top); }
API int lm_render(void* p, int w, int h, int spp, int seed, float pixAng, float* rgb, float* alb, float* nrm, float* aux, int cx0, int cy0, int cx1, int cy1) {
  Ctx* c = (Ctx*)p; Globals& g = c->G; g.scene = c->top; g.tex = c->tex.data(); g.mat = c->mat.data(); g.part = c->part.data(); g.inst = c->inst.data(); g.light = c->light.data(); g.nlight = (int)c->light.size(); g.w = w; g.h = h; g.spp = spp; g.seed = seed; g.pixAng = pixAng;
  if (!g.envBg.d) { float z[6] = {0, 0, 0, 0, 0, 0}; lm_env(p, 3, z, 2, 1, 0, 1); } unsigned m = 1; while (m < (unsigned)spp) m <<= 1; m -= 1;
  const int S = 32; int nx = (cx1 - cx0 + S - 1) / S, ny = (cy1 - cy0 + S - 1) / S; std::atomic<int> next(0); auto work = [&]() { _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON); while (true) { int k = next++; if (k >= nx * ny) break; int x = cx0 + (k % nx) * S, y = cy0 + (k / nx) * S; lume_tile(&g, x, y, std::min(x + S, cx1), std::min(y + S, cy1), rgb, alb, nrm, aux, m); } };
  std::vector<std::thread> th; for (int i = 1; i < c->threads; i++) th.emplace_back(work); work(); for (auto& t : th) t.join(); return 0;
}
API int lm_denoise(void* p, int w, int h, const float* rgb, const float* alb, const float* nrm, float* out, int quality) {
  Ctx* c = (Ctx*)p; if (!c->od) { c->od = oidnNewDevice(OIDN_DEVICE_TYPE_CPU); oidnSetDeviceInt(c->od, "numThreads", c->threads); oidnSetDeviceBool(c->od, "setAffinity", false); oidnCommitDevice(c->od); }
  if (!c->of || c->ow != w || c->oh != h || c->oq != quality || c->oc != rgb || c->oo != out || c->oa != alb || c->on != nrm) {
    if (c->of) oidnReleaseFilter(c->of); OIDNFilter f = oidnNewFilter(c->od, "RT"); oidnSetSharedFilterImage(f, "color", (void*)rgb, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0); if (alb) oidnSetSharedFilterImage(f, "albedo", (void*)alb, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0); if (alb && nrm) oidnSetSharedFilterImage(f, "normal", (void*)nrm, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
    oidnSetSharedFilterImage(f, "output", out, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0); oidnSetFilterBool(f, "hdr", true); oidnSetFilterInt(f, "quality", quality == 2 ? OIDN_QUALITY_HIGH : quality == 1 ? OIDN_QUALITY_BALANCED : OIDN_QUALITY_FAST); oidnCommitFilter(f); c->of = f; c->ow = w; c->oh = h; c->oq = quality; c->oc = rgb; c->oa = alb; c->on = nrm; c->oo = out;
  }
  oidnExecuteFilter(c->of); const char* e; if (oidnGetDeviceError(c->od, &e) != OIDN_ERROR_NONE) { fprintf(stderr, "[lume] oidn: %s\n", e); return 1; } return 0;
}
API int lm_sizes(int k) { return k == 0 ? sizeof(Mat) : k == 1 ? sizeof(Light) : k == 2 ? sizeof(Cam) : k == 3 ? sizeof(Hole) : sizeof(Globals); }
extern "C" void lume_fbm(int, const float*, int, float, float, float*); extern "C" int lume_size(int);
API void lm_fbm(int n, const float* p, int oct, float lac, float gain, float* o) { std::thread a([&] { lume_fbm(n / 2, p, oct, lac, gain, o); }); lume_fbm(n - n / 2, p + 3 * (n / 2), oct, lac, gain, o + n / 2); a.join(); }
API int lm_isizes(int k) { return lume_size(k); }
