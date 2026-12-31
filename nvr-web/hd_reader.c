// macOS, FFmpeg 9. One read-only main stream per process. URL via stdin.
// stdout: width/height, stream PTS, sequence. Three NV12 slots in anonymous shared memory.
#include <sys/mman.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>

static enum AVPixelFormat video_format(AVCodecContext *ctx, const enum AVPixelFormat *formats) {
    (void)ctx;
    for (; *formats != AV_PIX_FMT_NONE; formats++)
        if (*formats == AV_PIX_FMT_VIDEOTOOLBOX) return *formats;
    return AV_PIX_FMT_NONE;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int fd = atoi(argv[1]);
    size_t size = 0;
    uint64_t seq = 0;
    unsigned char *ring = NULL;
    char url[2048];
    if (!fgets(url, sizeof url, stdin)) return 1;
    url[strcspn(url, "\r\n")] = 0;
    av_log_set_level(AV_LOG_QUIET);
    alarm(15);
    AVFormatContext *fmt = NULL;
    AVDictionary *opts = NULL;
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    av_dict_set(&opts, "allowed_media_types", "video", 0);
    av_dict_set(&opts, "timeout", "6000000", 0);
    if (avformat_open_input(&fmt, url, NULL, &opts) < 0) return 2;
    int index = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (index < 0) return 3;
    AVStream *stream = fmt->streams[index];
    const AVCodec *decoder = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!decoder) return 4;
    AVCodecContext *ctx = avcodec_alloc_context3(decoder);
    if (!ctx || avcodec_parameters_to_context(ctx, stream->codecpar) < 0) return 5;
    ctx->get_format = video_format;
    ctx->thread_count = 1;
    ctx->pkt_timebase = stream->time_base;
    if (av_hwdevice_ctx_create(&ctx->hw_device_ctx, AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
                               NULL, NULL, 0) < 0 || avcodec_open2(ctx, decoder, NULL) < 0) return 6;
    AVPacket *pkt = av_packet_alloc();
    AVFrame *hw = av_frame_alloc(), *cpu = av_frame_alloc();
    double last = -INFINITY;
    while (av_read_frame(fmt, pkt) >= 0) {
        int ret = pkt->stream_index == index ? avcodec_send_packet(ctx, pkt) : -1;
        av_packet_unref(pkt);
        if (ret < 0) continue;
        while (avcodec_receive_frame(ctx, hw) == 0) {
            if (hw->pts == AV_NOPTS_VALUE) continue;
            double pts = hw->pts * av_q2d(stream->time_base);
            if (pts < last + .190) continue;
            last = pts;
            av_frame_unref(cpu);
            cpu->format = AV_PIX_FMT_NV12;
            if (av_hwframe_transfer_data(cpu, hw, 0) < 0 || cpu->format != AV_PIX_FMT_NV12) return 7;
            if (hw->width < 1280 || hw->width > 4096 || hw->height < 720 ||
                hw->height > 2304 || hw->width*9 != hw->height*16 ||
                hw->width%2 || hw->height%2) return 8;
            size_t stride = (size_t)hw->width*hw->height*3/2 + sizeof(seq);
            if (!ring) {
                size = stride;
                if (ftruncate(fd, 3*size)) return 11;
                ring = mmap(NULL, 3*size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
                if (ring == MAP_FAILED) return 11;
            }
            if (size != stride) return 8;
            ++seq;
            unsigned char *slot = ring + (seq%3)*size;
            _Atomic uint64_t *generation = (_Atomic uint64_t *)slot;
            atomic_store(generation, 0);
            unsigned char *out = slot + sizeof(seq);
            for (int plane = 0; plane < 2; plane++) {
                if (cpu->linesize[plane] < hw->width) return 8;
                for (int y = 0; y < (hw->height >> plane); y++) {
                    memcpy(out, cpu->data[plane] + y*cpu->linesize[plane], hw->width);
                    out += hw->width;
                }
            }
            atomic_store(generation, seq);
            uint32_t shape[] = {hw->width, hw->height};
            if (fwrite(shape, sizeof shape, 1, stdout) != 1 ||
                fwrite(&pts, sizeof pts, 1, stdout) != 1 ||
                fwrite(&seq, sizeof seq, 1, stdout) != 1) return 9;
            if (fflush(stdout)) return 9;
            alarm(7);
        }
    }
    return 10;
}
