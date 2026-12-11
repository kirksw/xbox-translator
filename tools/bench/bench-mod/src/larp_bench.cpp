// larp_bench.asi — Deterministic high-load benchmark plugin for GTA VI (1.0.2.1) via ViceHook + xbox-translator.
//
// Dormant unless LARP_BENCH_ACTIVE=1 is set in the environment.
// Coordinates with xbox-translator's LARP_BENCH_OUT harness via two Win32 manual-reset events:
//   - Local\LarpBenchStart : signaled after scene setup & warm-up finish
//   - Local\LarpBenchStop  : signaled after the fixed frame-stepped camera sweep finishes
//
// Environment variables:
//   LARP_BENCH_ACTIVE=1          Enable benchmark run (otherwise plugin stays dormant)
//   LARP_BENCH_MODE=city_drive   "city_drive" (500m downtown boulevard spline, default) or "orbit" (legacy 28m arc)
//   LARP_BENCH_ANCHOR=save|x,y,z Scene anchor ("save" = player's spawn position, or explicit "x,y,z")
//   LARP_BENCH_HOUR=18           Locked clock hour (0..23)
//   LARP_BENCH_MIN=30            Locked clock minute (0..59)
//   LARP_BENCH_WEATHER=am_thunder_storm  Weather preset (sunny, am_clear, am_heavyrain, am_thunder_storm, etc.)
//   LARP_BENCH_VEHICLES=48       Number of deterministic high-poly vehicles to spawn along the route (0..64)
//   LARP_BENCH_PEDS=32           Number of deterministic peds to spawn along the route (0..64)
//   LARP_BENCH_AMBIENT=0         Ambient traffic/ped density multiplier (0 = 100% deterministic, 1 = live traffic)
//   LARP_BENCH_WARMUP=120        Warm-up frames before signaling Local\LarpBenchStart
//   LARP_BENCH_FRAMES=600        Timed camera-sweep frames before signaling Local\LarpBenchStop

#include "natives.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

std::atomic<bool> g_registered{false};
HANDLE g_singleInstanceMutex = nullptr;

void benchLog(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::string line = std::string("[larp_bench] ") + buf;
    logLine(line.c_str());
}

std::string envStr(const char* name, const char* defVal) {
    char buf[256];
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return defVal;
    return std::string(buf, n);
}

int envInt(const char* name, int defVal, int lo, int hi) {
    std::string s = envStr(name, "");
    if (s.empty()) return defVal;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str()) return defVal;
    return std::clamp(static_cast<int>(v), lo, hi);
}

float envFloat(const char* name, float defVal, float lo, float hi) {
    std::string s = envStr(name, "");
    if (s.empty()) return defVal;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || !std::isfinite(v)) return defVal;
    return std::clamp(v, lo, hi);
}

uint32_t joaat(const std::string& s) {
    uint32_t h = 0;
    for (unsigned char c : s) {
        h += static_cast<uint8_t>(std::tolower(c));
        h += h << 10;
        h ^= h >> 6;
    }
    h += h << 3;
    h ^= h >> 11;
    h += h << 15;
    return h;
}

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

// MurmurHash3_x64_128 lower-case model key (GTA VI 1.0.2.1 model table).
uint64_t modelKey(const char* rawName) {
    std::string s(rawName);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const uint8_t* data = reinterpret_cast<const uint8_t*>(s.data());
    const size_t len = s.size();
    const size_t nblocks = len / 16;
    uint64_t h1 = 0, h2 = 0;
    const uint64_t c1 = 0x87c37b91114253d5ULL, c2 = 0x4cf5ad432745937fULL;
    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1, k2;
        std::memcpy(&k1, data + i * 16, 8);
        std::memcpy(&k2, data + i * 16 + 8, 8);
        k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
        k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
    }
    const uint8_t* tail = data + nblocks * 16;
    uint64_t k1 = 0, k2 = 0;
    switch (len & 15) {
        case 15: k2 ^= uint64_t(tail[14]) << 48; [[fallthrough]];
        case 14: k2 ^= uint64_t(tail[13]) << 40; [[fallthrough]];
        case 13: k2 ^= uint64_t(tail[12]) << 32; [[fallthrough]];
        case 12: k2 ^= uint64_t(tail[11]) << 24; [[fallthrough]];
        case 11: k2 ^= uint64_t(tail[10]) << 16; [[fallthrough]];
        case 10: k2 ^= uint64_t(tail[9]) << 8; [[fallthrough]];
        case 9:  k2 ^= uint64_t(tail[8]);
                 k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
        case 8:  k1 ^= uint64_t(tail[7]) << 56; [[fallthrough]];
        case 7:  k1 ^= uint64_t(tail[6]) << 48; [[fallthrough]];
        case 6:  k1 ^= uint64_t(tail[5]) << 40; [[fallthrough]];
        case 5:  k1 ^= uint64_t(tail[4]) << 32; [[fallthrough]];
        case 4:  k1 ^= uint64_t(tail[3]) << 24; [[fallthrough]];
        case 3:  k1 ^= uint64_t(tail[2]) << 16; [[fallthrough]];
        case 2:  k1 ^= uint64_t(tail[1]) << 8; [[fallthrough]];
        case 1:  k1 ^= uint64_t(tail[0]);
                 k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1; break;
        default: break;
    }
    h1 ^= len; h2 ^= len;
    h1 += h2; h2 += h1;
    h1 = fmix64(h1); h2 = fmix64(h2);
    h1 += h2;
    return h1;
}

Vector3 makeVec(float x, float y, float z) {
    Vector3 v{};
    v.x = x; v.y = y; v.z = z; v._w = 0.0f;
    return v;
}

bool parseCoords(const std::string& s, Vector3* out) {
    float x = 0, y = 0, z = 0;
    if (std::sscanf(s.c_str(), "%f,%f,%f", &x, &y, &z) == 3) {
        *out = makeVec(x, y, z);
        return true;
    }
    return false;
}

// Verified 1.0.2.1 vehicle models (varied super/sports/SUV/muscle for high mesh & shader diversity).
const char* const kVehicles[] = {
    "cheetah2", "emerus", "furia", "infernus2", "italirsx", "tempesta",
    "thrax", "zorrusso", "banshee", "buffalo", "buffalo6", "coquette4",
    "dominator9", "gauntlet5", "baller8", "cavalcade3", "toros", "jugular",
    "paragon", "sultan", "vectre", "vstr", "jubilee", "patriot3"
};
constexpr size_t kNumVehicleModels = sizeof(kVehicles) / sizeof(kVehicles[0]);

constexpr uint64_t kKnownPedKey = 0x6B13B6B43F959856ULL;

struct BenchConfig {
    std::string mode = "city_drive";
    bool useExplicitAnchor = false;
    Vector3 anchor{};
    int hour = 18;
    int minute = 30;
    std::string weather = "am_thunder_storm";
    int vehicles = 48;
    int peds = 32;
    float ambientDensity = 0.0f;
    int warmupFrames = 120;
    int timedFrames = 600;
};

BenchConfig loadConfig() {
    BenchConfig cfg;
    cfg.mode = envStr("LARP_BENCH_MODE", "city_drive");
    for (char& c : cfg.mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string anchorStr = envStr("LARP_BENCH_ANCHOR", "save");
    if (anchorStr != "save" && parseCoords(anchorStr, &cfg.anchor)) {
        cfg.useExplicitAnchor = true;
    }
    cfg.hour = envInt("LARP_BENCH_HOUR", 18, 0, 23);
    cfg.minute = envInt("LARP_BENCH_MIN", 30, 0, 59);
    cfg.weather = envStr("LARP_BENCH_WEATHER", "am_thunder_storm");
    cfg.vehicles = envInt("LARP_BENCH_VEHICLES", 36, 0, 48);
    cfg.peds = envInt("LARP_BENCH_PEDS", 28, 0, 48);
    cfg.ambientDensity = envFloat("LARP_BENCH_AMBIENT", 0.0f, 0.0f, 2.0f);
    cfg.warmupFrames = envInt("LARP_BENCH_WARMUP", 120, 10, 600);
    cfg.timedFrames = envInt("LARP_BENCH_FRAMES", 600, 30, 3600);
    return cfg;
}

void holdEnvironment(const BenchConfig& cfg, Hash weatherHash, int frameIdx) {
    const float d = cfg.ambientDensity;
    VEHICLE::SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d);
    VEHICLE::SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d);
    VEHICLE::SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME(d);
    PED::SET_PED_DENSITY_MULTIPLIER_THIS_FRAME(d);
    PED::SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME(d);
    PED::_SET_AMBIENT_PED_DENSITY_MULTIPLIER_THIS_FRAME(d);
    CLOCK::SET_CLOCK_TIME(cfg.hour, cfg.minute, 0, FALSE);
    CLOCK::PAUSE_CLOCK(TRUE, FALSE);
    if ((frameIdx % 60) == 0) {
        MISC::SET_WEATHER_TYPE(weatherHash, TRUE, FALSE, TRUE, 0.0f, FALSE, FALSE);
        PED::SET_CREATE_RANDOM_COPS(FALSE);
    }
}

float findGroundZ(float x, float y, float fallbackZ) {
    float gz = 0.0f;
    Vector3 normal{};
    if (MISC::GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD(makeVec(x, y, fallbackZ + 45.0f),
                                                   reinterpret_cast<Any>(&gz),
                                                   reinterpret_cast<Any>(&normal))) {
        if (gz > -200.0f && gz < 2000.0f) return gz;
    }
    return fallbackZ;
}

struct RoadPoint {
    Vector3 pos;
    float headingDeg;  // GTA heading: 0 = +Y (North), -90 = +X (East)
};

// Builds a deterministic wide downtown skyline & boulevard loop around `anchor`
// (~900 m total path length, elevated 14..22 m above ground so it never clips buildings
// while sweeping across dense downtown blocks, wet streets, and traffic).
std::vector<RoadPoint> buildRoadRoute(const Vector3& anchor, int numWaypoints, float /*stepMeters*/) {
    std::vector<RoadPoint> pts;
    pts.reserve(numWaypoints);

    const float rx = 140.0f;
    const float ry = 180.0f;
    for (int i = 0; i < numWaypoints; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(std::max(1, numWaypoints - 1));
        const float ang = u * 2.0f * kPi;
        const float x = anchor.x + std::sin(ang) * rx;
        const float y = anchor.y + std::cos(ang) * ry - ry;  // starts right at anchor
        const float gz = findGroundZ(x, y, anchor.z);
        const float dx = std::cos(ang) * rx;
        const float dy = -std::sin(ang) * ry;
        const float headingDeg = std::atan2(-dx, dy) * kRadToDeg;
        pts.push_back({makeVec(x, y, gz), headingDeg});
    }

    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 1; i + 1 < pts.size(); ++i) {
            pts[i].pos.z = 0.25f * pts[i - 1].pos.z + 0.5f * pts[i].pos.z + 0.25f * pts[i + 1].pos.z;
        }
    }
    return pts;
}

RoadPoint sampleRoute(const std::vector<RoadPoint>& pts, float t) {
    if (pts.empty()) return {makeVec(0, 0, 0), 0.0f};
    if (pts.size() == 1) return pts[0];
    t = std::clamp(t, 0.0f, 1.0f);
    const float fidx = t * static_cast<float>(pts.size() - 1);
    const size_t i0 = std::min(static_cast<size_t>(fidx), pts.size() - 2);
    const size_t i1 = i0 + 1;
    const float u = fidx - static_cast<float>(i0);

    const Vector3& a = pts[i0].pos;
    const Vector3& b = pts[i1].pos;
    Vector3 p = makeVec(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u);
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float h = (dx * dx + dy * dy > 1e-4f) ? (std::atan2(-dx, dy) * kRadToDeg) : pts[i0].headingDeg;
    return {p, h};
}

void setOrbitCameraPose(int cam, bool useScriptCam, Ped me, const Vector3& anchor, float t) {
    const float angle = (-0.65f + 1.30f * t) * kPi;
    const float radius = 28.0f + 8.0f * std::sin(t * 2.0f * kPi);
    const float height = 6.5f + 5.0f * std::sin(t * kPi);

    const float cx = anchor.x + std::cos(angle) * radius;
    const float cy = anchor.y + std::sin(angle) * radius;
    const float cz = anchor.z + height;

    const float dx = anchor.x - cx;
    const float dy = anchor.y - cy;
    const float dz = (anchor.z + 1.5f) - cz;
    const float horiz = std::sqrt(dx * dx + dy * dy);
    const float pitchDeg = std::atan2(dz, horiz) * kRadToDeg;
    const float yawDeg = std::atan2(-dx, dy) * kRadToDeg;

    if (useScriptCam && cam >= 0) {
        CAM::SET_CAM_COORD(cam, makeVec(cx, cy, cz), FALSE);
        CAM::SET_CAM_ROT(cam, makeVec(pitchDeg, 0.0f, yawDeg), 2, FALSE);
        CAM::SET_CAM_FOV(cam, 62.0f);
    } else if (me.valid()) {
        ENTITY::SET_ENTITY_COORDS(me, makeVec(cx, cy, cz), FALSE, FALSE, FALSE, FALSE, -1.0f);
    }
}

void setCityDriveCameraPose(int cam, bool useScriptCam, Ped me,
                            const std::vector<RoadPoint>& route, float t, int frameIdx) {
    // Sweep smoothly along the downtown skyline & avenue loop, looking inward/ahead across dense city blocks.
    const RoadPoint here = sampleRoute(route, t * 0.92f);
    const RoadPoint ahead = sampleRoute(route, std::min(1.0f, t * 0.92f + 0.08f));

    const float elev = 16.0f + 6.0f * std::sin(t * 2.0f * kPi);
    const float swayDeg = 22.0f * std::sin(t * 3.0f * kPi);
    const Vector3 camPos = makeVec(here.pos.x, here.pos.y, here.pos.z + elev);

    const float dx = ahead.pos.x - camPos.x;
    const float dy = ahead.pos.y - camPos.y;
    const float dz = (ahead.pos.z + 4.0f) - camPos.z;
    const float horiz = std::max(1.0f, std::sqrt(dx * dx + dy * dy));
    const float pitchDeg = std::clamp(std::atan2(dz, horiz) * kRadToDeg - 4.0f, -20.0f, 5.0f);
    const float yawDeg = std::atan2(-dx, dy) * kRadToDeg + swayDeg;

    // Velocity vector for streaming pre-fetch along the city loop.
    const float velScale = 28.0f / horiz;
    const Vector3 camVel = makeVec(dx * velScale, dy * velScale, 0.0f);
    STREAMING::SET_FOCUS_POS_AND_VEL(camPos, camVel);

    // Keep player entity synced near camera so streaming/RT/LODs stay centered.
    if (me.valid() && (frameIdx % 20) == 0) {
        ENTITY::SET_ENTITY_COORDS(me, makeVec(here.pos.x, here.pos.y, here.pos.z + 2.0f),
                                  FALSE, FALSE, FALSE, FALSE, -1.0f);
    }

    if (useScriptCam && cam >= 0) {
        if (!CAM::IS_CAM_RENDERING(cam)) {
            CAM::SET_CAM_ACTIVE(cam, TRUE);
            CAM::RENDER_SCRIPT_CAMS(TRUE, FALSE, 0, TRUE, FALSE, 0);
        }
        CAM::SET_CAM_COORD(cam, camPos, FALSE);
        CAM::SET_CAM_ROT(cam, makeVec(pitchDeg, 0.0f, yawDeg), 2, FALSE);
        CAM::SET_CAM_FOV(cam, 75.0f);
    }
}

void scriptMain() {
    if (envStr("LARP_BENCH_ACTIVE", "0") != "1") {
        for (;;) {
            WAIT(5000);
        }
    }

    const BenchConfig cfg = loadConfig();
    const bool cityDrive = (cfg.mode != "orbit");
    const Hash weatherHash = joaat(cfg.weather);
    benchLog("Benchmark active! mode=%s weather=%s time=%02d:%02d vehicles=%d peds=%d ambient=%.2f warmup=%d frames=%d",
             cfg.mode.c_str(), cfg.weather.c_str(), cfg.hour, cfg.minute,
             cfg.vehicles, cfg.peds, cfg.ambientDensity, cfg.warmupFrames, cfg.timedFrames);

    HANDLE evStart = CreateEventW(nullptr, TRUE, FALSE, L"Local\\LarpBenchStart");
    HANDLE evStop = CreateEventW(nullptr, TRUE, FALSE, L"Local\\LarpBenchStop");
    if (!evStart || !evStop) {
        benchLog("ERROR: CreateEventW failed (err=%lu)", GetLastError());
    }

    // 1. Wait until Story Mode is live, faded in, and player has valid coordinates.
    Ped me{};
    Vector3 anchor{};
    int validTicks = 0;
    while (validTicks < 60) {
        me = PLAYER::PLAYER_PED_ID();
        if (me.valid() && CAM::IS_SCREEN_FADED_IN()) {
            Vector3 p = ENTITY::GET_ENTITY_COORDS(me, FALSE);
            if (std::fabs(p.x) > 1.0f || std::fabs(p.y) > 1.0f) {
                anchor = p;
                ++validTicks;
            }
        } else {
            validTicks = 0;
        }
        WAIT(0);
    }

    if (cfg.useExplicitAnchor) {
        anchor = cfg.anchor;
    }
    benchLog("Player live & faded in! Anchor=(%.2f, %.2f, %.2f)", anchor.x, anchor.y, anchor.z);

    // 2. Lock player state & teleport to anchor.
    ENTITY::SET_ENTITY_INVINCIBLE(me, TRUE);
    ENTITY::SET_ENTITY_VISIBLE(me, FALSE);
    ENTITY::FREEZE_ENTITY_POSITION(me, TRUE);
    ENTITY::SET_ENTITY_COORDS(me, makeVec(anchor.x, anchor.y, anchor.z + 2.0f), FALSE, FALSE, FALSE, FALSE, -1.0f);

    MISC::CLEAR_AREA(anchor, 250.0f, 0x0B5C0583);
    MISC::SET_WEATHER_TYPE(weatherHash, TRUE, FALSE, TRUE, 0.0f, FALSE, FALSE);
    CLOCK::SET_CLOCK_TIME(cfg.hour, cfg.minute, 0, FALSE);
    CLOCK::PAUSE_CLOCK(TRUE, FALSE);

    // Pre-stream around anchor.
    STREAMING::NEW_LOAD_SCENE_START_SPHERE(anchor, 180.0f, 0);
    for (int i = 0; i < 90; ++i) {
        holdEnvironment(cfg, weatherHash, i);
        if (i >= 30 && STREAMING::IS_LOAD_SCENE_LOADED()) break;
        WAIT(0);
    }
    STREAMING::NEW_LOAD_SCENE_STOP();

    std::vector<RoadPoint> route;
    if (cityDrive) {
        route = buildRoadRoute(anchor, 22, 24.0f);  // ~500m continuous downtown road corridor
        benchLog("Built city_drive route: %zu waypoints, start=(%.1f,%.1f,%.1f) -> end=(%.1f,%.1f,%.1f)",
                 route.size(),
                 route.front().pos.x, route.front().pos.y, route.front().pos.z,
                 route.back().pos.x, route.back().pos.y, route.back().pos.z);
    }

    // 3. Spawn deterministic high-poly vehicles inside the loaded anchor sphere.
    std::vector<Vehicle> spawnedVehs;
    spawnedVehs.reserve(cfg.vehicles);
    const int cols = 6;
    for (int i = 0; i < cfg.vehicles; ++i) {
        const int row = i / cols;
        const int col = i % cols;
        const float ox = (col - (cols - 1) * 0.5f) * 5.8f;
        const float oy = (row - 2.5f) * 8.0f;
        const float vx = anchor.x + ox;
        const float vy = anchor.y + oy;
        const float vz = findGroundZ(vx, vy, anchor.z) + 0.5f;
        const float headingRad = ((i % 2) == 0 ? 0.0f : kPi) + (col * 0.08f);

        const uint64_t key = modelKey(kVehicles[i % kNumVehicleModels]);
        Vehicle v{};
        holdEnvironment(cfg, weatherHash, i);
        if (spawnVehicle(key, makeVec(vx, vy, vz), headingRad, &v) && v.valid()) {
            ENTITY::FREEZE_ENTITY_POSITION(v, TRUE);
            ENTITY::SET_ENTITY_INVINCIBLE(v, TRUE);
            VEHICLE::SET_VEHICLE_ENGINE_ON(v, TRUE, TRUE, FALSE);
            VEHICLE::SET_VEHICLE_LIGHTS(v, 2);
            spawnedVehs.push_back(v);
        }
    }
    benchLog("Spawned %zu/%d vehicles", spawnedVehs.size(), cfg.vehicles);

    // 4. Spawn deterministic peds inside the loaded anchor sphere.
    std::vector<Ped> spawnedPeds;
    spawnedPeds.reserve(cfg.peds);
    for (int i = 0; i < cfg.peds; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(std::max(1, cfg.peds))) * 2.0f * kPi;
        const float r = 18.0f + (i % 4) * 3.5f;
        const float px = anchor.x + std::cos(a) * r;
        const float py = anchor.y + std::sin(a) * r;
        const float pz = findGroundZ(px, py, anchor.z) + 0.2f;
        const float headingRad = a + kPi;

        Ped p{};
        holdEnvironment(cfg, weatherHash, i);
        if (spawnPed(kKnownPedKey, makeVec(px, py, pz), headingRad, &p) && p.valid()) {
            ENTITY::FREEZE_ENTITY_POSITION(p, TRUE);
            ENTITY::SET_ENTITY_INVINCIBLE(p, TRUE);
            PED::SET_BLOCKING_OF_NON_TEMPORARY_EVENTS(p, TRUE);
            spawnedPeds.push_back(p);
        }
    }
    benchLog("Spawned %zu/%d peds", spawnedPeds.size(), cfg.peds);

    // 5. Create scripted camera.
    int cam = CAM::CREATE_CAMERA(joaat("DEFAULT_SCRIPTED_CAMERA"), FALSE);
    bool useScriptCam = false;
    if (cam >= 0) {
        CAM::SET_CAM_ACTIVE(cam, TRUE);
        if (cityDrive) {
            setCityDriveCameraPose(cam, true, me, route, 0.0f, 0);
        } else {
            setOrbitCameraPose(cam, true, me, anchor, 0.0f);
        }
        CAM::RENDER_SCRIPT_CAMS(TRUE, FALSE, 0, TRUE, FALSE, 0);
        for (int i = 0; i < 15; ++i) {
            holdEnvironment(cfg, weatherHash, i);
            WAIT(0);
        }
        useScriptCam = CAM::IS_CAM_RENDERING(cam) != 0;
        benchLog("Script camera handle=%d rendering=%d", cam, useScriptCam ? 1 : 0);
    }

    // 6. Warm-up sweep (settles streaming, shadow cascades, and PSOs).
    benchLog("Warm-up: %d frames...", cfg.warmupFrames);
    for (int i = 0; i < cfg.warmupFrames; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(std::max(1, cfg.warmupFrames - 1));
        holdEnvironment(cfg, weatherHash, i);
        if (cityDrive) {
            // Warm up at the start of the route, then return cleanly to t=0 before timed pass.
            setCityDriveCameraPose(cam, useScriptCam, me, route, t * 0.20f, i);
        } else {
            setOrbitCameraPose(cam, useScriptCam, me, anchor, t);
        }
        WAIT(0);
    }

    // Wait briefly if any fade-out occurred during warm-up.
    for (int i = 0; i < 120 && !CAM::IS_SCREEN_FADED_IN(); ++i) {
        holdEnvironment(cfg, weatherHash, i);
        WAIT(0);
    }
    if (cityDrive) {
        setCityDriveCameraPose(cam, useScriptCam, me, route, 0.0f, 0);
        for (int i = 0; i < 10; ++i) {
            holdEnvironment(cfg, weatherHash, i);
            WAIT(0);
        }
    }

    // 7. Timed deterministic camera sweep.
    benchLog("START timed pass (%s): %d frames (signaling Local\\LarpBenchStart)", cfg.mode.c_str(), cfg.timedFrames);
    if (evStart) SetEvent(evStart);

    for (int i = 0; i < cfg.timedFrames; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(std::max(1, cfg.timedFrames - 1));
        holdEnvironment(cfg, weatherHash, i);
        if (cityDrive) {
            setCityDriveCameraPose(cam, useScriptCam, me, route, t, i);
        } else {
            setOrbitCameraPose(cam, useScriptCam, me, anchor, t);
        }
        WAIT(0);
    }

    benchLog("STOP timed pass (signaling Local\\LarpBenchStop)");
    if (evStop) SetEvent(evStop);
    if (cityDrive) {
        STREAMING::CLEAR_FOCUS();
    }

    // Stay alive cleanly while xbox-translator flushes CSV and exits.
    for (;;) {
        WAIT(1000);
    }
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
        g_singleInstanceMutex = CreateMutexW(nullptr, TRUE, L"Local\\LarpBenchPluginRegistered");
        if (g_singleInstanceMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
            CloseHandle(g_singleInstanceMutex);
            g_singleInstanceMutex = nullptr;
            return TRUE;
        }
        if (!g_registered.exchange(true)) {
            scriptRegister(module, scriptMain);
        }
    } else if (reason == DLL_PROCESS_DETACH) {
        if (g_registered.exchange(false)) {
            scriptUnregister(module);
        }
        if (g_singleInstanceMutex) {
            CloseHandle(g_singleInstanceMutex);
            g_singleInstanceMutex = nullptr;
        }
    }
    return TRUE;
}
