// clouds: ellipsoid lobes give the body (field F in metres, >0 inside), cellular noise the billows. light: optical depth to the sun + diffused light from grids.
inline unsigned int h32(unsigned int x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
inline float sat(float x) { return clamp(x, 0.0f, 1.0f); }
inline float smo(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }
static float worley(float x, float y, float z) { // 1 at cell centres, 0 in the creases
  float fx = floor(x), fy = floor(y), fz = floor(z); int ix = (int)fx, iy = (int)fy, iz = (int)fz; x -= fx; y -= fy; z -= fz; float m = 9;
  for (uniform int k = -1; k <= 1; k++) for (uniform int j = -1; j <= 1; j++) for (uniform int i = -1; i <= 1; i++) {
    unsigned int h = h32((unsigned int)(ix + i) * 73856093U ^ (unsigned int)(iy + j) * 19349663U ^ (unsigned int)(iz + k) * 83492791U);
    float a = i + (float)(int)(h & 1023) * 0.000977f - x, b = j + (float)(int)((h >> 10) & 1023) * 0.000977f - y, c = k + (float)(int)((h >> 20) & 1023) * 0.000977f - z; m = min(m, a * a + b * b + c * c); }
  return 1 - min(sqrt(m), 1.0f);
}
static float billow(float x, float y, float z, uniform float s, uniform int oct, float &big) {
  uniform float f = 1 / s, a = 0.5f, w = 0; float v = 0; big = 0;
  for (uniform int i = 0; i < oct; i++) { float q = worley(x * f + 13.1f * i, y * f + 7.7f * i, z * f + 3.3f * i); if (i == 0) big = q; v += a * q; w += a; a *= 0.52f; f *= 2.13f; }
  return v / w;
}
struct Cl { float o[3], v[3]; int n[3]; float amp, scale, soft, sigma, base, bsoft; };
export void field(const uniform Cl * uniform C, uniform int nl, const uniform float lobe[], uniform float k, uniform float F[]) {
  for (uniform int z = 0; z < C->n[2]; z++) for (uniform int y = 0; y < C->n[1]; y++) foreach (x = 0 ... C->n[0]) {
    float px = C->o[0] + (x + 0.5f) * C->v[0]; uniform float py = C->o[1] + (y + 0.5f) * C->v[1], pz = C->o[2] + (z + 0.5f) * C->v[2]; float s = 0;
    for (uniform int i = 0; i < nl; i++) { const uniform float * uniform q = &lobe[6 * i]; float a = (px - q[0]) / q[3], b = (py - q[1]) / q[4], c = (pz - q[2]) / q[5]; uniform float r = min(q[3], q[5]); float d = (1 - sqrt(a * a + b * b + c * c)) * r; s += exp(clamp(d / k, -40.0f, 40.0f)); }
    F[(z * C->n[1] + y) * C->n[0] + x] = max(k * log(max(s, 1e-17f)), -4000.0f);
  }
}
inline float tri(const uniform float * uniform D, const uniform Cl * uniform C, float x, float y, float z) {
  x = clamp((x - C->o[0]) / C->v[0] - 0.5f, 0.0f, C->n[0] - 1.001f); y = clamp((y - C->o[1]) / C->v[1] - 0.5f, 0.0f, C->n[1] - 1.001f); z = clamp((z - C->o[2]) / C->v[2] - 0.5f, 0.0f, C->n[2] - 1.001f);
  int i = (int)x, j = (int)y, k = (int)z; float a = x - i, b = y - j, c = z - k; int n = C->n[0], m = C->n[0] * C->n[1], o = k * m + j * n + i;
  #pragma ignore warning(perf)
  float r0 = (D[o] * (1 - a) + D[o + 1] * a) * (1 - b) + (D[o + n] * (1 - a) + D[o + n + 1] * a) * b;
  #pragma ignore warning(perf)
  float r1 = (D[o + m] * (1 - a) + D[o + m + 1] * a) * (1 - b) + (D[o + m + n] * (1 - a) + D[o + m + n + 1] * a) * b;
  return r0 * (1 - c) + r1 * c;
}
inline float shape(const uniform Cl * uniform C, float F, float x, float y, float z, uniform int oct, float &big) { // 0..1
  float b = billow(x, y, z, C->scale, oct, big); float zz = z + 60 * (b - 0.5f); return smo(0, C->soft, F + C->amp * (b - 0.62f) * 2) * smo(C->base - C->bsoft, C->base + C->bsoft, zz);
}
export void density(const uniform Cl * uniform C, const uniform float F[], uniform int oct, uniform float D[]) {
  for (uniform int z = 0; z < C->n[2]; z++) for (uniform int y = 0; y < C->n[1]; y++) foreach (x = 0 ... C->n[0]) {
    int i = (z * C->n[1] + y) * C->n[0] + x; float f = F[i], d = 0, b; if (f > -C->amp * 1.3f) d = shape(C, f, C->o[0] + (x + 0.5f) * C->v[0], C->o[1] + (y + 0.5f) * C->v[1], C->o[2] + (z + 0.5f) * C->v[2], oct, b); D[i] = d; }
}
export void suntau(const uniform Cl * uniform C, const uniform float D[], const uniform float sun[3], uniform float T[]) { // sweep along y, the axis nearest to the sun
  uniform int nx = C->n[0], ny = C->n[1], nz = C->n[2]; uniform float ds = C->v[1] / sun[1], ox = sun[0] * ds / C->v[0], oz = sun[2] * ds / C->v[2];
  for (uniform int y = ny - 1; y >= 0; y--) for (uniform int z = 0; z < nz; z++) foreach (x = 0 ... nx) {
    int i = (z * ny + y) * nx + x; float t = 0.5f * D[i] * C->sigma * ds;
    if (y < ny - 1) { float a = x + ox; uniform float c = z + oz; if (a >= 0 && a < nx - 1.01f && c < nz - 1.01f) { int i0 = (int)a; float fa = a - i0; uniform int k0 = (uniform int)c; uniform float fc = c - k0; int o = (k0 * ny + y + 1) * nx + i0; uniform int m = nx * ny;
      #pragma ignore warning(perf)
      float tt = (T[o] * (1 - fa) + T[o + 1] * fa) * (1 - fc) + (T[o + m] * (1 - fa) + T[o + m + 1] * fa) * fc;
      #pragma ignore warning(perf)
      float dd = (D[o] * (1 - fa) + D[o + 1] * fa) * (1 - fc) + (D[o + m] * (1 - fa) + D[o + m + 1] * fa) * fc; t += tt + 0.5f * dd * C->sigma * ds; } }
    T[i] = t; }
}
inline float hg(float c, uniform float g) { float d = 1 + g * g - 2 * g * c; return (1 - g * g) * 0.0795775f / (d * sqrt(d)); }
// one cloud, front to back into L (rgb) and T. AL, AX: air light and transparency by (azimuth from sun, elevation, distance)
export void draw(const uniform Cl * uniform C, const uniform float F[], const uniform float Ts[], const uniform float Js[], const uniform float Ja[], const uniform float sun[3], const uniform float E[3], const uniform float A[3], uniform int W, uniform int H, uniform int x0, uniform int x1, uniform int y0, uniform int y1, const uniform float AL[], const uniform float AX[], uniform int na, uniform int ne, uniform int nd, uniform float dmax, uniform int oct, uniform float stepk, uniform float L[], uniform float T[]) {
  uniform float b0 = C->o[0], b1 = C->o[1], b2 = C->o[2], c0 = b0 + C->n[0] * C->v[0], c1 = b1 + C->n[1] * C->v[1], c2 = b2 + C->n[2] * C->v[2]; uniform float mx = C->amp * 0.76f;
  foreach_tiled (yy = y0 ... y1, xx = x0 ... x1) {
    int xw = xx % W; int id = yy * W + xw; float Tr = T[id]; if (Tr > 0.004f) {
      float th = (yy + 0.5f) / H * 3.14159265f, ph = ((xw + 0.5f) / W - 0.5f) * 6.2831853f; float st = sin(th), dx = st * cos(ph), dy = st * sin(ph), dz = cos(th); float ix = 1 / (abs(dx) < 1e-7f ? 1e-7f : dx), iy = 1 / (abs(dy) < 1e-7f ? 1e-7f : dy), iz = 1 / (abs(dz) < 1e-7f ? 1e-7f : dz);
      float ta = max(max(min(b0 * ix, c0 * ix), min(b1 * iy, c1 * iy)), max(min(b2 * iz, c2 * iz), 1.0f)), tb = min(min(max(b0 * ix, c0 * ix), max(b1 * iy, c1 * iy)), max(b2 * iz, c2 * iz));
      if (ta < tb) {
        float mu = dx * sun[0] + dy * sun[1] + dz * sun[2]; float P[4]; uniform float g = 0.88f, a = 1; for (uniform int i = 0; i < 4; i++) { P[i] = a * (0.65f * hg(mu, g) + 0.35f * hg(mu, 0.45f * g - 0.12f)); g *= 0.62f; a *= 0.62f; }
        float t = ta + (tb - ta) * 0; float jit = (float)(h32((unsigned int)id * 2654435761U) >> 8) * 5.96e-8f; float hs = clamp(ta * stepk, 9.0f, 70.0f); t += hs * jit; float r = 0, gg = 0, bb = 0, dep = 0, wsum = 0;
        for (uniform int k = 0; k < 900; k++) {
          if (t >= tb || Tr < 0.004f) break; float x = dx * t, y = dy * t, z = dz * t; float f = tri(F, C, x, y, z);
          if (f < -mx) { t += max((-mx - f) * 0.7f, hs); continue; }
          float big, d = shape(C, f, x, y, z, oct, big);
          if (d > 0.002f) {
            float al = 1 - exp(-d * C->sigma * hs); float b2_, d2 = shape(C, tri(F, C, x + sun[0] * 45, y + sun[1] * 45, z + sun[2] * 45), x + sun[0] * 45, y + sun[1] * 45, z + sun[2] * 45, max(oct - 1, 1), b2_);
            float tau = max(tri(Ts, C, x + sun[0] * 60, y + sun[1] * 60, z + sun[2] * 60), 0.0f) + 0.5f * (d + d2) * C->sigma * 60; float s = 0; uniform float q = 1; for (uniform int i = 0; i < 4; i++) { s += P[i] * exp(-min(q * tau, 50.0f)); q *= 0.42f; }
            float cre = 0.62f + 0.75f * big * smo(0, 1, d2 * 0.4f + 0.6f); float js = tri(Js, C, x, y, z) * cre, ja = tri(Ja, C, x, y, z) * cre; float w = Tr * al; float s0 = s + js;
            r += w * (E[0] * s0 + A[0] * ja); gg += w * (E[1] * s0 + A[1] * ja); bb += w * (E[2] * s0 + A[2] * ja); dep += w * t; wsum += w; Tr *= 1 - al;
          }
          t += hs;
        }
        if (wsum > 0) { // air in front
          float ds = dep / wsum; float daz = acos(clamp((dx * sun[0] + dy * sun[1]) / max(sqrt((dx * dx + dy * dy) * (sun[0] * sun[0] + sun[1] * sun[1])), 1e-6f), -1.0f, 1.0f)) * 0.318309886f; float u = min(pow(daz, 0.6666667f) * (na - 1), na - 1.001f), v = min(sqrt(max(asin(clamp(dz, 0.0f, 1.0f)) * 0.63661977f, 0.0f)) * (ne - 1), ne - 1.001f), w = min(sqrt(ds / dmax) * (nd - 1), nd - 1.001f);
          int i = (int)u, j = (int)v, k = (int)w; float fu = u - i, fv = v - j, fw = w - k; float al[3], ax[3]; for (uniform int q = 0; q < 3; q++) { al[q] = 0; ax[q] = 0; }
          for (uniform int c = 0; c < 8; c++) { uniform int ci = c & 1, cj = (c >> 1) & 1, ck = c >> 2; float ww = (ci ? fu : 1 - fu) * (cj ? fv : 1 - fv) * (ck ? fw : 1 - fw); int o = 3 * (((i + ci) * ne + j + cj) * nd + k + ck);
            #pragma ignore warning(perf)
            for (uniform int q = 0; q < 3; q++) { al[q] += ww * AL[o + q]; ax[q] += ww * AX[o + q]; } }
          #pragma ignore warning(perf)
          { L[3 * id] += r * ax[0] + wsum * al[0]; L[3 * id + 1] += gg * ax[1] + wsum * al[1]; L[3 * id + 2] += bb * ax[2] + wsum * al[2]; T[id] = Tr; }
        }
      }
    }
  }
}
