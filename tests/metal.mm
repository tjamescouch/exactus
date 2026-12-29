// Runs kernels/exactus.metal on this Mac's GPU, compiled by the driver from source. argv[1]: the .metal file.
// Reads: rows monomials epochs batch lr lam gmax tau n, then rows, targets, masks, starting weights. Prints weights, then predictions.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
#include <vector>
struct Plan { unsigned rows, monomials, epochs, batch; float lr, lam, gmax, tau; };
template <class T> static std::vector<T> read(unsigned n) { std::vector<T> v(n); for (auto& a : v) std::cin >> a; return v; }

int main(int, char** argv) { @autoreleasepool {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice(); if (!device) { std::puts("no device"); return 3; }
  NSError* error = nil; NSString* source = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
  id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
  if (!library) { std::cerr << error.localizedDescription.UTF8String << "\n"; return 1; }
  id<MTLCommandQueue> queue = [device newCommandQueue];
  auto buffer = [&](const auto& v) { return [device newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared]; };
  auto pipe = [&](NSString* name) { NSError* e = nil; return [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&e]; };
  Plan p; unsigned n;
  while (std::cin >> p.rows >> p.monomials >> p.epochs >> p.batch >> p.lr >> p.lam >> p.gmax >> p.tau >> n) {
    auto rows = read<unsigned>(p.rows); auto y = read<float>(p.rows); auto masks = read<unsigned>(p.monomials); auto w = read<float>(p.monomials);
    std::vector<unsigned> all(1u << n); for (unsigned i = 0; i < all.size(); i++) all[i] = i;
    std::vector<float> zero(all.size());
    id<MTLBuffer> br = buffer(rows), by = buffer(y), bm = buffer(masks), bw = buffer(w), ba = buffer(all), bo = buffer(zero);
    id<MTLCommandBuffer> commands = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
    auto dispatch = [&](NSString* name, std::vector<id<MTLBuffer>> b, unsigned count) {
      [e setComputePipelineState:pipe(name)]; [e setBytes:&p length:sizeof p atIndex:0];
      for (unsigned i = 0; i < b.size(); i++) [e setBuffer:b[i] offset:0 atIndex:i + 1];
      [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    };
    dispatch(@"exactusFitStep", {br, by, bm, bw}, 1); dispatch(@"exactusPredict", {ba, bo, bm, bw}, (unsigned)all.size());
    [e endEncoding]; [commands commit]; [commands waitUntilCompleted];
    if (commands.error) { std::cerr << commands.error.localizedDescription.UTF8String << "\n"; return 1; }
    for (unsigned i = 0; i < p.monomials; i++) std::printf("%.9g ", ((float*)bw.contents)[i]);
    std::printf("\n"); for (unsigned i = 0; i < all.size(); i++) std::printf("%.9g ", ((float*)bo.contents)[i]);
    std::printf("\n");
  }
} }
