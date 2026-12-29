// The existing solver (src/gpu/metal/mc_network_metal.mm) and the generated kernel (kernels/exactus.metal, compiled as
// C++) on the same numbers. Reads problems from stdin, prints one line of weights from each and one of predictions from each.
#include <cstdio>
#include <iostream>
#include "../src/gpu/metal/mc_network_metal.mm"
#include "../kernels/exactus.metal"

static void print(const std::vector<float>& v) { for (float a : v) std::printf("%.9g ", a); std::printf("\n"); }

int main() {
  unsigned N, D, degree, epochs, batch; float lr, lambda, gmax;
  while (std::cin >> N >> D >> degree >> epochs >> batch >> lr >> lambda >> gmax) {
    std::vector<unsigned> rows(N); std::vector<float> y(N), X, every;
    for (auto& r : rows) std::cin >> r;
    for (auto& v : y) std::cin >> v;
    for (unsigned r : rows) for (unsigned j = 0; j < D; j++) X.push_back((r >> j) & 1 ? 1.f : -1.f);
    for (unsigned r = 0; r < 1u << D; r++) for (unsigned j = 0; j < D; j++) every.push_back((r >> j) & 1 ? 1.f : -1.f);
    metalsp::set_train_hyperparams(lambda, gmax);
    const auto w = metalsp::mc_network_fit(X, y, {}, lr, (int)epochs, (int)batch, (int)degree, nullptr);
    // The old solver also has monomials with repeated inputs. x*x is 1, so each is the monomial of the inputs left over.
    std::vector<unsigned> masks, index;
    for (unsigned k = 0; k < w.size(); k++) { metalsp::decode_monomial_indices(k, D, degree, index); unsigned m = 0; for (unsigned j : index) m ^= 1u << j; masks.push_back(m); }
    std::vector<float> mine(w.size(), 0.f), out;
    const ExactusPlan plan{N, (unsigned)w.size(), epochs, batch, lr, lambda, gmax, 0.f};
    exactus_fit(plan, rows.data(), y.data(), masks.data(), mine.data());
    for (unsigned r = 0; r < 1u << D; r++) out.push_back(exactus_predict(plan, r, masks.data(), mine.data()));
    for (unsigned m : masks) std::printf("%u ", m);
    std::printf("\n"); print(w); print(mine); print(metalsp::mc_network_predict(every, w, (int)D, (int)degree, nullptr)); print(out);
  }
}
