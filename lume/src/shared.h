// lume: data shared between the C++ host and the ISPC kernels
#pragma once
#ifdef ISPC
#define PTR(T) uniform T * uniform
typedef unsigned int8 u8;
typedef unsigned int16 u16;
typedef unsigned int32 u32;
#else
#include <stdint.h>
#define PTR(T) T *
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
#endif

struct Tex {
  PTR(u32) d;             // packed RGBA8, all mips
  int w, h, levels, srgb;
  int off[16];
};

// material flags
#define MF_VCOL 1         // multiply base by vertex colour
#define MF_DROP 2         // passing through this un-masks the world (see Globals.mask)
#define MF_CAMEMIT 4      // emission only seen by camera/specular rays
#define MF_FLAT 8         // ignore vertex normals
#define MF_BACKDARK 16    // back faces are black (one sided)
#define MF_NOFOG 32       // no fog in front of this
#define MF_EMITV 64       // multiply emission by vertex colour

struct Mat {
  float base[3]; float rough;
  float metal, spec, coat, coatRough;
  float trans, glass, ior; int thin;
  float emit[3]; int light;
  float absorb[3]; int flags;
  int tBase, tRough, tBump, tEmit;
  int tAlpha, tNormal, tTrans, tMetal;
  float bumpAmt, uvSx, uvSy, uvOx;
  float uvOy; int proj; float projS; float sheen;
  float nScale, nAmt, nbScale, nbAmt;
  float hueVar, valVar, satVar, roughVar;
  float irid, iridScale; int kind; float uvRot;
  float p[16];
};

struct Part {
  PTR(float) P; PTR(float) P1; PTR(float) N; PTR(float) UV;
  PTR(u32) C; PTR(u32) I; PTR(u16) FM;
  int mat; int nv; int nf; int pad;
};

struct Inst {
  PTR(float) X0; PTR(float) X1; PTR(float) tint;
  int partBase, n; int seed; int pad;
};

struct Light {            // type 0 quad (c,u,v half extents), 1 sphere (c, r), 2 disc
  int type; float c[3];
  float u[3]; float r;
  float v[3]; float area;
  float n[3]; int two;
  float L[3]; float spot; // spot: cosine power lobe around n (0 = lambert)
};

struct Env {
  PTR(float) d;           // rgb float, w*h*3
  int w, h; float rot; float gain;
  PTR(float) cdfV; PTR(float) cdfU; // importance tables cw x ch
  int cw, ch; float avg[3]; float total;
};

struct Cam {
  float o0[3], x0[3], y0[3], z0[3];
  float o1[3], x1[3], y1[3], z1[3];
  float po[3], px[3], py[3], pz[3];   // previous frame, for motion vectors
  float aperture, focus0, focus1; int blades;
  float bladeRot; int pano; float shutter; float squeeze;
};

struct Hole {
  float c[3]; float rs;               // centre, Schwarzschild radius
  float ax[3]; float rin;             // disc axis
  float ex[3]; float rout;            // disc x axis (for angle)
  float reach, gain, phase, opac;
  float hot[3]; float thick;
  float warm[3]; float swirl;
  float cool[3]; float dopp;
  float grain, ringGain, turb, seed;
};

struct Globals {
  RTCScene scene;
  PTR(Tex) tex; PTR(Mat) mat; PTR(Part) part; PTR(Inst) inst; PTR(Light) light;
  int nlight, w, h, spp;
  Env envBg, envLit;
  Cam cam;
  Hole hole;
  float sunDir[3]; float sunCos;
  float sunE[3]; float sunVis;        // irradiance; radiance scale of visible disc
  float fogCol[3]; float fogD;        // height fog: density at z0
  float fogSun[3]; float fogH;
  float fogZ0, fogG, haze, time;
  float hazeCol[3]; float mask;       // mask: 1 = world hidden unless seen through a drop
  float amb[3]; float clampI;
  float clampD; int maxDiff, maxIter, seed;
  int hasCut, holeOn, sunOn, dropIn;
  float pixAng; float fogMax; float minRough; int nee2;
};
