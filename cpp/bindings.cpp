// nanobind binding for the Multi-Canny gray-map generator.
//
// Exposes a single function:
//
//   multi_canny(image, invert=False) -> ndarray (H, W) uint8
//
// where `image` is either H x W uint8 (grayscale) or H x W x 3 uint8 (BGR).
// Output is dark-on-white by default (matches `toMultiCanny` without
// `--invert`); pass invert=True for bright-on-black.
//
// The numerical pipeline (BGR->GRAY -> Gaussian k=3 -> 255-step Canny sweep
// -> log-density value mapping) is identical to
// edgeDetect/toMultiCanny/main.cpp; the heavy work is delegated to the
// vendored Canny.{h,cpp}.

#include "Canny.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace nb = nanobind;

namespace {

constexpr double UPPER_DENSITY = 25.0;

uchar valFn(double pct)
{
    static const double logBlack = std::log10(UPPER_DENSITY);
    static const double logWhite = std::log10(0.1);
    if (pct >= UPPER_DENSITY) return 0;
    if (pct < 0.1) pct = 0.1;
    double t = (std::log10(pct) - logBlack) / (logWhite - logBlack);
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    int value = 1 + static_cast<int>(std::round(t * 254.0));
    if (value < 1) value = 1;
    if (value > 255) value = 255;
    return static_cast<uchar>(value);
}

void gauss3(const cv::Mat& src, cv::Mat& dst)
{
    const int k = 3;
    const double sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;  // = 0.8
    cv::GaussianBlur(src, dst, cv::Size(k, k), sigma);
}

void buildGrayMap(const cv::Mat& src8u, cv::Mat& grayResult)
{
    Canny mc;
    mc.prepare(src8u);

    grayResult = cv::Mat::zeros(src8u.size(), CV_8UC1);

    int zeroStreak = 0;
    cv::Mat e;
    for (int low = 1; low <= 255; ++low) {
        double high = low * 2.5;
        int nz = mc.apply(static_cast<double>(low), high, e);
        if (nz == 0) {
            if (++zeroStreak >= 3) break;
            continue;
        }
        zeroStreak = 0;

        double pct = 100.0 * static_cast<double>(nz) /
                              static_cast<double>(e.total());
        if (pct >= UPPER_DENSITY) continue;
        uchar value = valFn(pct);
        grayResult.setTo(value, e);
    }
}

}  // namespace

using ImgIn = nb::ndarray<uint8_t, nb::device::cpu, nb::c_contig>;
using ImgOut = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>;

ImgOut multi_canny(ImgIn img, bool invert)
{
    if (img.ndim() != 2 && img.ndim() != 3)
        throw std::invalid_argument(
            "multi_canny: expected a 2D (gray) or 3D (BGR) uint8 array");

    const int H = static_cast<int>(img.shape(0));
    const int W = static_cast<int>(img.shape(1));

    cv::Mat gray;
    if (img.ndim() == 3) {
        if (img.shape(2) != 3)
            throw std::invalid_argument(
                "multi_canny: 3D array must have exactly 3 channels (BGR)");
        cv::Mat bgr(H, W, CV_8UC3, const_cast<uint8_t*>(img.data()));
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    } else {
        // Clone so cv::Mat owns a contiguous buffer independent of the
        // Python-owned input.
        cv::Mat src(H, W, CV_8UC1, const_cast<uint8_t*>(img.data()));
        gray = src.clone();
    }

    cv::Mat blurred;
    gauss3(gray, blurred);

    cv::Mat result;
    buildGrayMap(blurred, result);

    if (!invert) result = 255 - result;  // default: dark lines on white

    // Hand the buffer to Python with a capsule that frees it on GC.
    const size_t n = static_cast<size_t>(H) * static_cast<size_t>(W);
    auto* out = new uint8_t[n];
    std::memcpy(out, result.data, n);
    nb::capsule owner(out, [](void* p) noexcept {
        delete[] static_cast<uint8_t*>(p);
    });

    size_t shape[2] = {static_cast<size_t>(H), static_cast<size_t>(W)};
    return ImgOut(out, 2, shape, owner);
}

NB_MODULE(_multicanny, m)
{
    m.doc() = "Multi-Canny edge map generator (C++ via nanobind).";
    m.def("multi_canny", &multi_canny,
          nb::arg("image"), nb::arg("invert") = false,
          "Compute the multi-level Canny gray map of an image.\n\n"
          "image  : H x W uint8 (gray) or H x W x 3 uint8 (BGR) numpy array.\n"
          "invert : False (default) -> dark lines on white background;\n"
          "         True            -> bright lines on black background.\n"
          "Returns a new H x W uint8 array.");
}
