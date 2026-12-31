// Native macOS accelerator for fastcua:
// 1. Streaming ScreenCaptureKit (SCStream) frame buffer + zero-copy thumbnail extraction
// 2. Fast C/ObjC AX tree BFS with AXVisibleChildren, AXEnabled, container AXValue skip, and handle pool
//
// Compiled on demand via clang -O3 -shared -fobjc-arc ...

#import <Foundation/Foundation.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <os/lock.h>
#import <mach/mach_time.h>
#import <stdint.h>
#import <stdlib.h>
#import <string.h>

static double fc_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

// ============================================================================
// PART 1: ScreenCaptureKit streaming frame cache
// ============================================================================

static os_unfair_lock g_sck_lock = OS_UNFAIR_LOCK_INIT;
static uint8_t *g_sck_buf = NULL;
static size_t g_sck_buf_cap = 0;
static int g_sck_w = 0;
static int g_sck_h = 0;
static double g_sck_disp_x = 0.0;
static double g_sck_disp_y = 0.0;
static double g_sck_disp_w = 0.0;
static double g_sck_disp_h = 0.0;
static double g_sck_sx = 1.0;
static double g_sck_sy = 1.0;
static uint64_t g_sck_seq = 0;
static int g_sck_state = 0; // 0=idle, 1=starting, 2=running, -1=failed

@interface FcSCKOutput : NSObject <SCStreamOutput, SCStreamDelegate>
@end

@implementation FcSCKOutput
- (void)stream:(SCStream *)stream didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer ofType:(SCStreamOutputType)type {
    if (type != SCStreamOutputTypeScreen || !sampleBuffer || !CMSampleBufferIsValid(sampleBuffer)) return;

    // Only accept complete frames (macOS sends Idle/Blank frames when display is unchanged)
    CFArrayRef attArr = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
    if (attArr && CFArrayGetCount(attArr) > 0) {
        CFDictionaryRef att = (CFDictionaryRef)CFArrayGetValueAtIndex(attArr, 0);
        if (att) {
            CFTypeRef statusRef = CFDictionaryGetValue(att, (__bridge const void *)SCStreamFrameInfoStatus);
            if (statusRef && CFGetTypeID(statusRef) == CFNumberGetTypeID()) {
                NSInteger st = 0;
                CFNumberGetValue((CFNumberRef)statusRef, kCFNumberNSIntegerType, &st);
                if (st != SCFrameStatusComplete) return;
            }
        }
    }

    CVImageBufferRef pb = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!pb) return;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;

    size_t w = CVPixelBufferGetWidth(pb);
    size_t h = CVPixelBufferGetHeight(pb);
    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);

    if (src && w > 0 && h > 0) {
        size_t row_bytes = w * 4;
        size_t need = row_bytes * h;
        os_unfair_lock_lock(&g_sck_lock);
        if (need > g_sck_buf_cap) {
            uint8_t *nb = (uint8_t *)realloc(g_sck_buf, need);
            if (nb) {
                g_sck_buf = nb;
                g_sck_buf_cap = need;
            }
        }
        if (g_sck_buf && need <= g_sck_buf_cap) {
            if (bpr == row_bytes) {
                memcpy(g_sck_buf, src, need);
            } else {
                for (size_t y = 0; y < h; y++) {
                    memcpy(g_sck_buf + y * row_bytes, src + y * bpr, row_bytes);
                }
            }
            g_sck_w = (int)w;
            g_sck_h = (int)h;
            if (g_sck_disp_w > 0 && g_sck_disp_h > 0) {
                g_sck_sx = (double)w / g_sck_disp_w;
                g_sck_sy = (double)h / g_sck_disp_h;
            }
            g_sck_seq++;
        }
        os_unfair_lock_unlock(&g_sck_lock);
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    os_unfair_lock_lock(&g_sck_lock);
    g_sck_state = -1;
    os_unfair_lock_unlock(&g_sck_lock);
}
@end

static SCStream *g_sck_stream = nil;
static FcSCKOutput *g_sck_delegate = nil;
static dispatch_queue_t g_sck_queue = nil;

int fc_sck_start(int max_fps) {
    if (@available(macOS 12.3, *)) {
        os_unfair_lock_lock(&g_sck_lock);
        if (g_sck_state == 1 || g_sck_state == 2) {
            int st = g_sck_state;
            os_unfair_lock_unlock(&g_sck_lock);
            return st;
        }
        g_sck_state = 1;
        os_unfair_lock_unlock(&g_sck_lock);

        if (max_fps < 5) max_fps = 5;
        if (max_fps > 60) max_fps = 60;

        if (!g_sck_queue) {
            g_sck_queue = dispatch_queue_create("fastcua.sck.video", DISPATCH_QUEUE_SERIAL);
        }
        if (!g_sck_delegate) {
            g_sck_delegate = [[FcSCKOutput alloc] init];
        }

        [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                   onScreenWindowsOnly:YES
                                                     completionHandler:^(SCShareableContent *content, NSError *error) {
            if (error || !content || content.displays.count == 0) {
                os_unfair_lock_lock(&g_sck_lock);
                g_sck_state = -1;
                os_unfair_lock_unlock(&g_sck_lock);
                return;
            }
            CGDirectDisplayID mainID = CGMainDisplayID();
            SCDisplay *target = content.displays.firstObject;
            for (SCDisplay *d in content.displays) {
                if (d.displayID == mainID) {
                    target = d;
                    break;
                }
            }

            CGRect bounds = CGDisplayBounds(target.displayID);
            // Use logical point dimensions by default (4x less bandwidth & 2x faster Vision OCR);
            // set FASTCUA_SCK_RETINA=1 to capture full native Retina backing pixels.
            size_t px_w = (size_t)target.width;
            size_t px_h = (size_t)target.height;
            const char *ret_env = getenv("FASTCUA_SCK_RETINA");
            if (ret_env && (strcmp(ret_env, "1") == 0 || strcmp(ret_env, "true") == 0)) {
                CGDisplayModeRef mode = CGDisplayCopyDisplayMode(target.displayID);
                if (mode) {
                    size_t mw = CGDisplayModeGetPixelWidth(mode);
                    size_t mh = CGDisplayModeGetPixelHeight(mode);
                    if (mw > 0 && mh > 0) {
                        px_w = mw;
                        px_h = mh;
                    }
                    CGDisplayModeRelease(mode);
                }
            }

            os_unfair_lock_lock(&g_sck_lock);
            g_sck_disp_x = bounds.origin.x;
            g_sck_disp_y = bounds.origin.y;
            g_sck_disp_w = bounds.size.width;
            g_sck_disp_h = bounds.size.height;
            g_sck_sx = (bounds.size.width > 0) ? ((double)px_w / bounds.size.width) : 1.0;
            g_sck_sy = (bounds.size.height > 0) ? ((double)px_h / bounds.size.height) : 1.0;
            os_unfair_lock_unlock(&g_sck_lock);

            SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:target excludingWindows:@[]];
            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = px_w;
            cfg.height = px_h;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.minimumFrameInterval = CMTimeMake(1, max_fps);
            cfg.queueDepth = 2;
            cfg.showsCursor = NO;

            SCStream *stream = [[SCStream alloc] initWithFilter:filter configuration:cfg delegate:g_sck_delegate];
            NSError *addErr = nil;
            BOOL ok = [stream addStreamOutput:g_sck_delegate
                                         type:SCStreamOutputTypeScreen
                           sampleHandlerQueue:g_sck_queue
                                        error:&addErr];
            if (!ok || addErr) {
                os_unfair_lock_lock(&g_sck_lock);
                g_sck_state = -1;
                os_unfair_lock_unlock(&g_sck_lock);
                return;
            }
            [stream startCaptureWithCompletionHandler:^(NSError *startErr) {
                os_unfair_lock_lock(&g_sck_lock);
                if (startErr) {
                    g_sck_state = -1;
                } else {
                    g_sck_stream = stream;
                    g_sck_state = 2;
                }
                os_unfair_lock_unlock(&g_sck_lock);
            }];
        }];
        return 1;
    }
    return -1;
}

void fc_sck_stop(void) {
    SCStream *st = nil;
    os_unfair_lock_lock(&g_sck_lock);
    st = g_sck_stream;
    g_sck_stream = nil;
    g_sck_state = 0;
    os_unfair_lock_unlock(&g_sck_lock);
    if (st) {
        [st stopCaptureWithCompletionHandler:^(NSError * _Nullable err) { (void)err; }];
    }
}

int fc_sck_status(uint64_t *out_seq, double *out_bounds) {
    os_unfair_lock_lock(&g_sck_lock);
    int st = g_sck_state;
    uint64_t seq = g_sck_seq;
    if (out_bounds) {
        out_bounds[0] = g_sck_disp_x;
        out_bounds[1] = g_sck_disp_y;
        out_bounds[2] = g_sck_disp_w;
        out_bounds[3] = g_sck_disp_h;
    }
    os_unfair_lock_unlock(&g_sck_lock);
    if (out_seq) *out_seq = seq;
    return st;
}

// Grab a cropped RGB frame directly from latest SCStream BGRA buffer.
// Returns 0 on success, -1 if unavailable/outside display, -2 if buffer too small (out_w/out_h filled).
int fc_sck_grab_rgb(
    double rx, double ry, double rw, double rh,
    uint8_t *out_rgb, size_t out_cap,
    int *out_w, int *out_h,
    double *out_ox, double *out_oy,
    double *out_sx, double *out_sy,
    uint64_t *out_seq
) {
    os_unfair_lock_lock(&g_sck_lock);
    if (g_sck_state != 2 || g_sck_seq == 0 || !g_sck_buf || g_sck_w <= 0 || g_sck_h <= 0) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    // Check that requested rect is inside the captured display (1pt tolerance)
    if (rx < g_sck_disp_x - 1.0 || ry < g_sck_disp_y - 1.0 ||
        (rx + rw) > (g_sck_disp_x + g_sck_disp_w + 1.0) ||
        (ry + rh) > (g_sck_disp_y + g_sck_disp_h + 1.0)) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    int px0 = (int)llround((rx - g_sck_disp_x) * g_sck_sx);
    int py0 = (int)llround((ry - g_sck_disp_y) * g_sck_sy);
    int px1 = (int)llround((rx + rw - g_sck_disp_x) * g_sck_sx);
    int py1 = (int)llround((ry + rh - g_sck_disp_y) * g_sck_sy);
    if (px0 < 0) px0 = 0;
    if (py0 < 0) py0 = 0;
    if (px1 > g_sck_w) px1 = g_sck_w;
    if (py1 > g_sck_h) py1 = g_sck_h;
    int cw = px1 - px0;
    int ch = py1 - py0;
    if (cw <= 0 || ch <= 0) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    size_t need = (size_t)cw * (size_t)ch * 3;
    *out_w = cw;
    *out_h = ch;
    *out_ox = g_sck_disp_x + (double)px0 / g_sck_sx;
    *out_oy = g_sck_disp_y + (double)py0 / g_sck_sy;
    *out_sx = g_sck_sx;
    *out_sy = g_sck_sy;
    *out_seq = g_sck_seq;
    if (!out_rgb || out_cap < need) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -2;
    }

    const size_t src_stride = (size_t)g_sck_w * 4;
    uint8_t *dst = out_rgb;
    for (int y = 0; y < ch; y++) {
        const uint8_t *src = g_sck_buf + (size_t)(py0 + y) * src_stride + (size_t)px0 * 4;
        for (int x = 0; x < cw; x++) {
            dst[0] = src[2]; // R
            dst[1] = src[1]; // G
            dst[2] = src[0]; // B
            dst += 3;
            src += 4;
        }
    }
    os_unfair_lock_unlock(&g_sck_lock);
    return 0;
}

// Fast zero-alloc grayscale thumbnail straight from SCStream BGRA cache (<0.1ms)
int fc_sck_grab_thumb(
    double rx, double ry, double rw, double rh,
    int target_w,
    uint8_t *out_gray, size_t out_cap,
    int *out_tw, int *out_th,
    uint64_t *out_seq
) {
    os_unfair_lock_lock(&g_sck_lock);
    if (g_sck_state != 2 || g_sck_seq == 0 || !g_sck_buf || g_sck_w <= 0 || g_sck_h <= 0) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    if (rx < g_sck_disp_x - 1.0 || ry < g_sck_disp_y - 1.0 ||
        (rx + rw) > (g_sck_disp_x + g_sck_disp_w + 1.0) ||
        (ry + rh) > (g_sck_disp_y + g_sck_disp_h + 1.0)) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    int px0 = (int)llround((rx - g_sck_disp_x) * g_sck_sx);
    int py0 = (int)llround((ry - g_sck_disp_y) * g_sck_sy);
    int px1 = (int)llround((rx + rw - g_sck_disp_x) * g_sck_sx);
    int py1 = (int)llround((ry + rh - g_sck_disp_y) * g_sck_sy);
    if (px0 < 0) px0 = 0;
    if (py0 < 0) py0 = 0;
    if (px1 > g_sck_w) px1 = g_sck_w;
    if (py1 > g_sck_h) py1 = g_sck_h;
    int cw = px1 - px0;
    int ch = py1 - py0;
    if (cw <= 0 || ch <= 0) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -1;
    }
    double f = (cw > target_w && target_w > 0) ? ((double)target_w / (double)cw) : 1.0;
    int tw = (f < 1.0) ? (int)(cw * f) : cw;
    int th = (f < 1.0) ? (int)(ch * f) : ch;
    if (tw < 1) tw = 1;
    if (th < 1) th = 1;
    *out_tw = tw;
    *out_th = th;
    *out_seq = g_sck_seq;
    size_t need = (size_t)tw * (size_t)th;
    if (!out_gray || out_cap < need) {
        os_unfair_lock_unlock(&g_sck_lock);
        return -2;
    }
    const size_t src_stride = (size_t)g_sck_w * 4;
    for (int ty = 0; ty < th; ty++) {
        int sy = py0 + (int)((int64_t)ty * ch / th);
        const uint8_t *row = g_sck_buf + (size_t)sy * src_stride;
        uint8_t *dst = out_gray + (size_t)ty * (size_t)tw;
        for (int tx = 0; tx < tw; tx++) {
            int sx = px0 + (int)((int64_t)tx * cw / tw);
            const uint8_t *p = row + (size_t)sx * 4;
            // Fast luminance approximation (matches BT.601 closely)
            dst[tx] = (uint8_t)((p[2] * 77 + p[1] * 150 + p[0] * 29) >> 8);
        }
    }
    os_unfair_lock_unlock(&g_sck_lock);
    return 0;
}

// ============================================================================
// PART 2: Native C/ObjC AX tree BFS + handle pool
// ============================================================================

#define FC_AX_SLOTS 8

typedef struct {
    uint32_t gen;
    AXUIElementRef *els;
    int32_t count;
    int32_t cap;
} FcAxPool;

static os_unfair_lock g_ax_lock = OS_UNFAIR_LOCK_INIT;
static FcAxPool g_ax_pools[FC_AX_SLOTS];
static uint32_t g_ax_next_gen = 1;

static void fc_ax_pool_clear(FcAxPool *p) {
    if (p->els) {
        for (int32_t i = 0; i < p->count; i++) {
            if (p->els[i]) CFRelease(p->els[i]);
        }
        free(p->els);
        p->els = NULL;
    }
    p->count = 0;
    p->cap = 0;
    p->gen = 0;
}

static AXUIElementRef fc_ax_pool_get_retained(uint32_t gen, int32_t idx) {
    AXUIElementRef ret = NULL;
    os_unfair_lock_lock(&g_ax_lock);
    for (int i = 0; i < FC_AX_SLOTS; i++) {
        if (g_ax_pools[i].gen == gen && idx >= 0 && idx < g_ax_pools[i].count) {
            ret = g_ax_pools[i].els[idx];
            if (ret) CFRetain(ret);
            break;
        }
    }
    os_unfair_lock_unlock(&g_ax_lock);
    return ret;
}

static uint32_t fc_ax_pool_commit(AXUIElementRef *els, int32_t count, int32_t cap) {
    os_unfair_lock_lock(&g_ax_lock);
    uint32_t gen = g_ax_next_gen++;
    if (gen == 0) gen = g_ax_next_gen++;
    int slot = (int)(gen % FC_AX_SLOTS);
    fc_ax_pool_clear(&g_ax_pools[slot]);
    g_ax_pools[slot].gen = gen;
    g_ax_pools[slot].els = els;
    g_ax_pools[slot].count = count;
    g_ax_pools[slot].cap = cap;
    os_unfair_lock_unlock(&g_ax_lock);
    return gen;
}

typedef struct {
    int32_t idx;
    int32_t depth;
    int32_t enabled;
    int32_t has_rect;
    double x, y, w, h;
    uint32_t role_off, role_len;
    uint32_t title_off, title_len;
    uint32_t desc_off, desc_len;
    uint32_t value_off, value_len;
    uint32_t ident_off, ident_len;
    uint32_t ph_off, ph_len;
} FcAxNodeRec;

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} FcStrBuf;

static void sb_append(FcStrBuf *sb, const char *s, size_t n, uint32_t *off, uint32_t *out_len) {
    if (!s || n == 0) {
        *off = 0;
        *out_len = 0;
        return;
    }
    if (n > 200) {
        // Trim on UTF-8 boundary
        n = 200;
        while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
    }
    if (sb->len + n + 1 > sb->cap) {
        size_t nc = sb->cap ? sb->cap * 2 : 16384;
        while (nc < sb->len + n + 1) nc *= 2;
        char *nd = (char *)realloc(sb->data, nc);
        if (!nd) {
            *off = 0;
            *out_len = 0;
            return;
        }
        sb->data = nd;
        sb->cap = nc;
    }
    *off = (uint32_t)sb->len;
    *out_len = (uint32_t)n;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len++] = '\0';
}

static int is_ax_err(CFTypeRef v) {
    if (!v) return 1;
    if (CFGetTypeID(v) == AXValueGetTypeID()) {
        return AXValueGetType((AXValueRef)v) == kAXValueAXErrorType;
    }
    return 0;
}

static void cf_to_sb(CFTypeRef v, FcStrBuf *sb, uint32_t *off, uint32_t *out_len) {
    *off = 0;
    *out_len = 0;
    if (!v || is_ax_err(v)) return;
    CFTypeID tid = CFGetTypeID(v);
    if (tid == CFBooleanGetTypeID()) return;
    if (tid == CFStringGetTypeID()) {
        CFStringRef cs = (CFStringRef)v;
        CFIndex clen = CFStringGetLength(cs);
        if (clen <= 0) return;
        if (clen > 200) clen = 200;
        char tmp[804];
        CFIndex used = 0;
        CFStringGetBytes(cs, CFRangeMake(0, clen), kCFStringEncodingUTF8, 0, false, (UInt8 *)tmp, sizeof(tmp) - 1, &used);
        if (used > 0) sb_append(sb, tmp, (size_t)used, off, out_len);
    } else if (tid == CFNumberGetTypeID()) {
        NSNumber *num = (__bridge NSNumber *)v;
        const char *u = [[num stringValue] UTF8String];
        if (u) sb_append(sb, u, strlen(u), off, out_len);
    }
}

static int cf_to_cstr(CFTypeRef v, char *buf, size_t cap) {
    if (!v || is_ax_err(v) || CFGetTypeID(v) != CFStringGetTypeID()) {
        if (cap > 0) buf[0] = '\0';
        return 0;
    }
    if (CFStringGetCString((CFStringRef)v, buf, (CFIndex)cap, kCFStringEncodingUTF8)) {
        return 1;
    }
    if (cap > 0) buf[0] = '\0';
    return 0;
}

static int role_is_leaf(const char *r) {
    return (strcmp(r, "AXStaticText") == 0 ||
            strcmp(r, "AXImage") == 0 ||
            strcmp(r, "AXCheckBox") == 0 ||
            strcmp(r, "AXRadioButton") == 0 ||
            strcmp(r, "AXSlider") == 0 ||
            strcmp(r, "AXIncrementor") == 0 ||
            strcmp(r, "AXDisclosureTriangle") == 0 ||
            strcmp(r, "AXValueIndicator") == 0);
}

static int role_wants_value(const char *r) {
    return (strcmp(r, "AXTextField") == 0 ||
            strcmp(r, "AXTextArea") == 0 ||
            strcmp(r, "AXComboBox") == 0 ||
            strcmp(r, "AXSearchField") == 0 ||
            strcmp(r, "AXStaticText") == 0 ||
            strcmp(r, "AXCheckBox") == 0 ||
            strcmp(r, "AXRadioButton") == 0 ||
            strcmp(r, "AXPopUpButton") == 0 ||
            strcmp(r, "AXSlider") == 0 ||
            strcmp(r, "AXValueIndicator") == 0);
}

static int role_prefers_visible_rows(const char *r) {
    return (strcmp(r, "AXTable") == 0 || strcmp(r, "AXOutline") == 0);
}

static int role_is_floating_subrole(const char *sr) {
    return (strcmp(sr, "AXFloatingWindow") == 0 ||
            strcmp(sr, "AXDialog") == 0 ||
            strcmp(sr, "AXSheet") == 0 ||
            strcmp(sr, "AXSystemDialog") == 0);
}

typedef struct {
    AXUIElementRef el;
    int32_t depth;
} FcQItem;

typedef struct {
    uint32_t gen;
    int32_t count;
    FcAxNodeRec *nodes;
    char *strings;
    size_t strings_len;
} FcAxSnapshotResult;

static void add_root_unique(AXUIElementRef *roots, int *nroots, int max_roots, CFTypeRef cand) {
    if (!cand || is_ax_err(cand) || *nroots >= max_roots) return;
    if (CFGetTypeID(cand) != AXUIElementGetTypeID()) return;
    AXUIElementRef el = (AXUIElementRef)cand;
    for (int i = 0; i < *nroots; i++) {
        if (CFEqual(roots[i], el)) return;
    }
    CFRetain(el);
    roots[(*nroots)++] = el;
}

FcAxSnapshotResult *fc_ax_snapshot(
    int pid,
    int include_menubar,
    int menubar_only,
    int max_nodes,
    double time_budget_ms,
    int has_clip,
    double clip_x, double clip_y, double clip_w, double clip_h
) {
    if (pid <= 0 || max_nodes <= 0) return NULL;
    double t0 = fc_now_ms();

    AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
    if (!app) return NULL;
    AXUIElementSetMessagingTimeout(app, 0.12f);

    // Single batched IPC for top-level app attributes
    CFStringRef appAttrKeys[4] = {
        CFSTR("AXFocusedWindow"),
        CFSTR("AXChildren"),
        CFSTR("AXWindows"),
        CFSTR("AXMenuBar"),
    };
    CFArrayRef appAttrNames = CFArrayCreate(NULL, (const void **)appAttrKeys, 4, &kCFTypeArrayCallBacks);
    CFArrayRef appVals = NULL;
    AXUIElementCopyMultipleAttributeValues(app, appAttrNames, 0, &appVals);
    CFRelease(appAttrNames);

    AXUIElementRef roots[16];
    int nroots = 0;

    if (appVals && CFArrayGetCount(appVals) == 4) {
        CFTypeRef focusedWin = CFArrayGetValueAtIndex(appVals, 0);
        CFTypeRef topKids = CFArrayGetValueAtIndex(appVals, 1);
        CFTypeRef wins = CFArrayGetValueAtIndex(appVals, 2);
        CFTypeRef menubar = CFArrayGetValueAtIndex(appVals, 3);

        if (!menubar_only) {
            add_root_unique(roots, &nroots, 16, focusedWin);
            if (topKids && !is_ax_err(topKids) && CFGetTypeID(topKids) == CFArrayGetTypeID()) {
                CFArrayRef arr = (CFArrayRef)topKids;
                CFIndex cnt = CFArrayGetCount(arr);
                CFStringRef rsKeys[2] = { CFSTR("AXRole"), CFSTR("AXSubrole") };
                CFArrayRef rsNames = CFArrayCreate(NULL, (const void **)rsKeys, 2, &kCFTypeArrayCallBacks);
                for (CFIndex i = 0; i < cnt && i < 16; i++) {
                    CFTypeRef c = CFArrayGetValueAtIndex(arr, i);
                    if (!c || CFGetTypeID(c) != AXUIElementGetTypeID()) continue;
                    AXUIElementSetMessagingTimeout((AXUIElementRef)c, 0.12f);
                    CFArrayRef rsv = NULL;
                    if (AXUIElementCopyMultipleAttributeValues((AXUIElementRef)c, rsNames, 0, &rsv) == kAXErrorSuccess && rsv && CFArrayGetCount(rsv) == 2) {
                        char rb[64], srb[64];
                        cf_to_cstr(CFArrayGetValueAtIndex(rsv, 0), rb, sizeof(rb));
                        cf_to_cstr(CFArrayGetValueAtIndex(rsv, 1), srb, sizeof(srb));
                        if (strcmp(rb, "AXMenu") == 0 || strcmp(rb, "AXPopover") == 0 || strcmp(rb, "AXSheet") == 0 ||
                            (strcmp(rb, "AXWindow") == 0 && role_is_floating_subrole(srb))) {
                            add_root_unique(roots, &nroots, 16, c);
                        }
                    }
                    if (rsv) CFRelease(rsv);
                }
                CFRelease(rsNames);
            }
            if (wins && !is_ax_err(wins) && CFGetTypeID(wins) == CFArrayGetTypeID()) {
                CFArrayRef arr = (CFArrayRef)wins;
                CFIndex cnt = CFArrayGetCount(arr);
                for (CFIndex i = 0; i < cnt && i < 4; i++) {
                    CFTypeRef w = CFArrayGetValueAtIndex(arr, i);
                    if (!w || CFGetTypeID(w) != AXUIElementGetTypeID()) continue;
                    AXUIElementSetMessagingTimeout((AXUIElementRef)w, 0.12f);
                    CFTypeRef sr = NULL;
                    if (AXUIElementCopyAttributeValue((AXUIElementRef)w, CFSTR("AXSubrole"), &sr) == kAXErrorSuccess && sr) {
                        char srb[64];
                        cf_to_cstr(sr, srb, sizeof(srb));
                        if (role_is_floating_subrole(srb)) {
                            add_root_unique(roots, &nroots, 16, w);
                        }
                        CFRelease(sr);
                    }
                }
            }
        }
        if (include_menubar || menubar_only) {
            add_root_unique(roots, &nroots, 16, menubar);
        }
    }
    if (appVals) CFRelease(appVals);
    if (nroots == 0 && !menubar_only) {
        add_root_unique(roots, &nroots, 16, app);
    }
    CFRelease(app);

    // Core batched attributes: excludes AXValue (fetched only for value-bearing roles) & AXChildren (only if AXVisibleChildren empty)
    CFStringRef nodeKeys[9] = {
        CFSTR("AXRole"),
        CFSTR("AXTitle"),
        CFSTR("AXDescription"),
        CFSTR("AXIdentifier"),
        CFSTR("AXPosition"),
        CFSTR("AXSize"),
        CFSTR("AXPlaceholderValue"),
        CFSTR("AXEnabled"),
        CFSTR("AXVisibleChildren"),
    };
    CFArrayRef nodeAttrNames = CFArrayCreate(NULL, (const void **)nodeKeys, 9, &kCFTypeArrayCallBacks);

    int32_t out_cap = max_nodes < 256 ? max_nodes : 256;
    FcAxNodeRec *out_nodes = (FcAxNodeRec *)calloc((size_t)out_cap, sizeof(FcAxNodeRec));
    AXUIElementRef *pool_els = (AXUIElementRef *)calloc((size_t)out_cap, sizeof(AXUIElementRef));
    int32_t out_n = 0;
    FcStrBuf sb = {NULL, 0, 0};

    size_t q_cap = 512;
    FcQItem *queue = (FcQItem *)malloc(q_cap * sizeof(FcQItem));
    size_t q_head = 0, q_tail = 0;

    for (int r = 0; r < nroots; r++) {
        // Queue takes ownership of root retain
        if (q_tail >= q_cap) {
            q_cap *= 2;
            queue = (FcQItem *)realloc(queue, q_cap * sizeof(FcQItem));
        }
        queue[q_tail++] = (FcQItem){roots[r], 0};
    }

    int visited = 0;
    while (q_head < q_tail && visited < max_nodes && (fc_now_ms() - t0) < time_budget_ms) {
        FcQItem cur = queue[q_head++];
        AXUIElementRef el = cur.el;
        visited++;

        AXUIElementSetMessagingTimeout(el, 0.12f);
        CFArrayRef vals = NULL;
        AXError err = AXUIElementCopyMultipleAttributeValues(el, nodeAttrNames, 0, &vals);
        if (err != kAXErrorSuccess || !vals || CFArrayGetCount(vals) < 9) {
            if (vals) CFRelease(vals);
            CFRelease(el);
            continue;
        }

        CFTypeRef v_role  = CFArrayGetValueAtIndex(vals, 0);
        CFTypeRef v_title = CFArrayGetValueAtIndex(vals, 1);
        CFTypeRef v_desc  = CFArrayGetValueAtIndex(vals, 2);
        CFTypeRef v_ident = CFArrayGetValueAtIndex(vals, 3);
        CFTypeRef v_pos   = CFArrayGetValueAtIndex(vals, 4);
        CFTypeRef v_size  = CFArrayGetValueAtIndex(vals, 5);
        CFTypeRef v_ph    = CFArrayGetValueAtIndex(vals, 6);
        CFTypeRef v_en    = CFArrayGetValueAtIndex(vals, 7);
        CFTypeRef v_vkids = CFArrayGetValueAtIndex(vals, 8);

        int has_rect = 0;
        double rx = 0, ry = 0, rw = 0, rh = 0;
        if (v_pos && v_size &&
            CFGetTypeID(v_pos) == AXValueGetTypeID() && CFGetTypeID(v_size) == AXValueGetTypeID()) {
            CGPoint pt;
            CGSize sz;
            if (AXValueGetValue((AXValueRef)v_pos, kAXValueCGPointType, &pt) &&
                AXValueGetValue((AXValueRef)v_size, kAXValueCGSizeType, &sz)) {
                has_rect = 1;
                rx = pt.x; ry = pt.y; rw = sz.width; rh = sz.height;
            }
        }

        // Clip off-screen subtrees immediately
        if (has_clip && has_rect && rw > 0 && rh > 0) {
            if ((rx + rw) <= clip_x || rx >= (clip_x + clip_w) ||
                (ry + rh) <= clip_y || ry >= (clip_y + clip_h)) {
                CFRelease(vals);
                CFRelease(el);
                continue;
            }
        }

        char role_buf[64];
        cf_to_cstr(v_role, role_buf, sizeof(role_buf));

        int enabled = 1;
        if (v_en && !is_ax_err(v_en) && CFGetTypeID(v_en) == CFBooleanGetTypeID()) {
            enabled = CFBooleanGetValue((CFBooleanRef)v_en) ? 1 : 0;
        }

        // Only fetch AXValue for value-bearing roles (skipping huge AXWebArea / containers)
        CFTypeRef v_val = NULL;
        if (role_wants_value(role_buf)) {
            int skip_full = 0;
            if (strcmp(role_buf, "AXTextArea") == 0) {
                CFTypeRef nch = NULL;
                if (AXUIElementCopyAttributeValue(el, CFSTR("AXNumberOfCharacters"), &nch) == kAXErrorSuccess && nch) {
                    if (CFGetTypeID(nch) == CFNumberGetTypeID()) {
                        long long cnt = 0;
                        CFNumberGetValue((CFNumberRef)nch, kCFNumberLongLongType, &cnt);
                        if (cnt > 2000) {
                            CFRange rng = CFRangeMake(0, 200);
                            AXValueRef rngVal = AXValueCreate(kAXValueCFRangeType, &rng);
                            if (rngVal) {
                                AXUIElementCopyParameterizedAttributeValue(el, CFSTR("AXStringForRange"), rngVal, &v_val);
                                CFRelease(rngVal);
                                skip_full = 1;
                            }
                        }
                    }
                    CFRelease(nch);
                }
            }
            if (!skip_full) {
                AXUIElementCopyAttributeValue(el, CFSTR("AXValue"), &v_val);
            }
        }

        if (out_n >= out_cap) {
            out_cap *= 2;
            out_nodes = (FcAxNodeRec *)realloc(out_nodes, (size_t)out_cap * sizeof(FcAxNodeRec));
            pool_els = (AXUIElementRef *)realloc(pool_els, (size_t)out_cap * sizeof(AXUIElementRef));
        }

        FcAxNodeRec *rec = &out_nodes[out_n];
        memset(rec, 0, sizeof(*rec));
        rec->idx = out_n;
        rec->depth = cur.depth;
        rec->enabled = enabled;
        rec->has_rect = has_rect;
        rec->x = rx; rec->y = ry; rec->w = rw; rec->h = rh;
        sb_append(&sb, role_buf, strlen(role_buf), &rec->role_off, &rec->role_len);
        cf_to_sb(v_title, &sb, &rec->title_off, &rec->title_len);
        cf_to_sb(v_desc, &sb, &rec->desc_off, &rec->desc_len);
        cf_to_sb(v_val, &sb, &rec->value_off, &rec->value_len);
        cf_to_sb(v_ident, &sb, &rec->ident_off, &rec->ident_len);
        cf_to_sb(v_ph, &sb, &rec->ph_off, &rec->ph_len);
        if (v_val) CFRelease(v_val);

        // Store retained element in pool (transfer ownership from queue item)
        pool_els[out_n] = el;
        out_n++;

        // Enqueue children: prefer AXVisibleChildren -> AXVisibleRows -> AXChildren (skip pure leaves)
        if (!role_is_leaf(role_buf)) {
            CFArrayRef kids = NULL;
            int release_kids = 0;
            if (v_vkids && !is_ax_err(v_vkids) && CFGetTypeID(v_vkids) == CFArrayGetTypeID() &&
                CFArrayGetCount((CFArrayRef)v_vkids) > 0) {
                kids = (CFArrayRef)v_vkids;
            } else {
                if (role_prefers_visible_rows(role_buf)) {
                    CFTypeRef vrows = NULL;
                    if (AXUIElementCopyAttributeValue(el, CFSTR("AXVisibleRows"), &vrows) == kAXErrorSuccess &&
                        vrows && CFGetTypeID(vrows) == CFArrayGetTypeID() && CFArrayGetCount((CFArrayRef)vrows) > 0) {
                        kids = (CFArrayRef)vrows;
                        release_kids = 1;
                    } else if (vrows) {
                        CFRelease(vrows);
                    }
                }
                if (!kids) {
                    CFTypeRef allk = NULL;
                    if (AXUIElementCopyAttributeValue(el, CFSTR("AXChildren"), &allk) == kAXErrorSuccess &&
                        allk && CFGetTypeID(allk) == CFArrayGetTypeID()) {
                        kids = (CFArrayRef)allk;
                        release_kids = 1;
                    } else if (allk) {
                        CFRelease(allk);
                    }
                }
            }
            if (kids) {
                CFIndex kcnt = CFArrayGetCount(kids);
                if (kcnt > 500) kcnt = 500;
                if (q_tail + (size_t)kcnt > q_cap) {
                    while (q_tail + (size_t)kcnt > q_cap) q_cap *= 2;
                    queue = (FcQItem *)realloc(queue, q_cap * sizeof(FcQItem));
                }
                for (CFIndex i = 0; i < kcnt; i++) {
                    CFTypeRef child = CFArrayGetValueAtIndex(kids, i);
                    if (child && CFGetTypeID(child) == AXUIElementGetTypeID()) {
                        CFRetain(child);
                        queue[q_tail++] = (FcQItem){(AXUIElementRef)child, cur.depth + 1};
                    }
                }
                if (release_kids) CFRelease(kids);
            }
        }
        CFRelease(vals);
    }

    // Release any remaining unvisited queue items
    while (q_head < q_tail) {
        CFRelease(queue[q_head++].el);
    }
    free(queue);
    CFRelease(nodeAttrNames);

    uint32_t gen = fc_ax_pool_commit(pool_els, out_n, out_cap);

    FcAxSnapshotResult *res = (FcAxSnapshotResult *)malloc(sizeof(FcAxSnapshotResult));
    res->gen = gen;
    res->count = out_n;
    res->nodes = out_nodes;
    res->strings = sb.data;
    res->strings_len = sb.len;
    return res;
}

void fc_ax_snapshot_free(FcAxSnapshotResult *res) {
    if (!res) return;
    free(res->nodes);
    free(res->strings);
    free(res);
}

int fc_ax_perform_action(uint32_t gen, int32_t idx, const char *action_utf8) {
    if (!action_utf8) return -1;
    AXUIElementRef el = fc_ax_pool_get_retained(gen, idx);
    if (!el) return -1;
    CFStringRef act = CFStringCreateWithCString(NULL, action_utf8, kCFStringEncodingUTF8);
    AXError err = AXUIElementPerformAction(el, act);
    CFRelease(act);
    CFRelease(el);
    return (err == kAXErrorSuccess) ? 0 : (int)err;
}

int fc_ax_set_value(uint32_t gen, int32_t idx, const char *val_utf8) {
    if (!val_utf8) return -1;
    AXUIElementRef el = fc_ax_pool_get_retained(gen, idx);
    if (!el) return -1;
    CFStringRef val = CFStringCreateWithCString(NULL, val_utf8, kCFStringEncodingUTF8);
    AXError err = AXUIElementSetAttributeValue(el, CFSTR("AXValue"), val);
    CFRelease(val);
    CFRelease(el);
    return (err == kAXErrorSuccess) ? 0 : (int)err;
}

int fc_ax_focus(uint32_t gen, int32_t idx) {
    AXUIElementRef el = fc_ax_pool_get_retained(gen, idx);
    if (!el) return -1;
    AXError err = AXUIElementSetAttributeValue(el, CFSTR("AXFocused"), kCFBooleanTrue);
    CFRelease(el);
    return (err == kAXErrorSuccess) ? 0 : (int)err;
}

int fc_ax_copy_actions(uint32_t gen, int32_t idx, char *buf, int cap) {
    if (!buf || cap <= 1) return -1;
    buf[0] = '\0';
    AXUIElementRef el = fc_ax_pool_get_retained(gen, idx);
    if (!el) return -1;
    CFArrayRef acts = NULL;
    AXError err = AXUIElementCopyActionNames(el, &acts);
    CFRelease(el);
    if (err != kAXErrorSuccess || !acts) return -1;
    int pos = 0;
    CFIndex cnt = CFArrayGetCount(acts);
    for (CFIndex i = 0; i < cnt; i++) {
        char tmp[128];
        if (cf_to_cstr(CFArrayGetValueAtIndex(acts, i), tmp, sizeof(tmp))) {
            int n = (int)strlen(tmp);
            if (pos + n + 2 < cap) {
                if (pos > 0) buf[pos++] = '\n';
                memcpy(buf + pos, tmp, (size_t)n);
                pos += n;
                buf[pos] = '\0';
            }
        }
    }
    CFRelease(acts);
    return pos;
}

int fc_ax_get_value_str(uint32_t gen, int32_t idx, char *buf, int cap) {
    if (!buf || cap <= 1) return -1;
    buf[0] = '\0';
    AXUIElementRef el = fc_ax_pool_get_retained(gen, idx);
    if (!el) return -1;
    CFTypeRef v = NULL;
    AXError err = AXUIElementCopyAttributeValue(el, CFSTR("AXValue"), &v);
    CFRelease(el);
    if (err != kAXErrorSuccess || !v) return -1;
    int ok = cf_to_cstr(v, buf, (size_t)cap);
    CFRelease(v);
    return ok ? 0 : -1;
}

int fc_ax_focused_rect(double *x, double *y, double *w, double *h, char *role_buf, int role_cap) {
    AXUIElementRef sys = AXUIElementCreateSystemWide();
    if (!sys) return -1;
    AXUIElementSetMessagingTimeout(sys, 0.05f);
    CFTypeRef foc = NULL;
    AXError err = AXUIElementCopyAttributeValue(sys, CFSTR("AXFocusedUIElement"), &foc);
    CFRelease(sys);
    if (err != kAXErrorSuccess || !foc || CFGetTypeID(foc) != AXUIElementGetTypeID()) {
        if (foc) CFRelease(foc);
        return -1;
    }
    CFStringRef keys[3] = { CFSTR("AXRole"), CFSTR("AXPosition"), CFSTR("AXSize") };
    CFArrayRef names = CFArrayCreate(NULL, (const void **)keys, 3, &kCFTypeArrayCallBacks);
    CFArrayRef vals = NULL;
    int ok = -1;
    if (AXUIElementCopyMultipleAttributeValues((AXUIElementRef)foc, names, 0, &vals) == kAXErrorSuccess &&
        vals && CFArrayGetCount(vals) == 3) {
        if (role_buf && role_cap > 0) cf_to_cstr(CFArrayGetValueAtIndex(vals, 0), role_buf, (size_t)role_cap);
        CFTypeRef vp = CFArrayGetValueAtIndex(vals, 1);
        CFTypeRef vs = CFArrayGetValueAtIndex(vals, 2);
        if (vp && vs && CFGetTypeID(vp) == AXValueGetTypeID() && CFGetTypeID(vs) == AXValueGetTypeID()) {
            CGPoint pt; CGSize sz;
            if (AXValueGetValue((AXValueRef)vp, kAXValueCGPointType, &pt) &&
                AXValueGetValue((AXValueRef)vs, kAXValueCGSizeType, &sz)) {
                *x = pt.x; *y = pt.y; *w = sz.width; *h = sz.height;
                ok = 0;
            }
        }
    }
    if (vals) CFRelease(vals);
    CFRelease(names);
    CFRelease(foc);
    return ok;
}
