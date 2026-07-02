#include <iostream>
#include <cmath>
#include <fftw3.h>
#include <fstream>
#include <vector>
#include <random>
#include <array>



const int    Nx = 256;
const int    Ny = 256;
const double Lx = 1.0;              
const double Ly = 1.0;

const double dx  = Lx / Nx;
const double dy  = Ly / Ny;
const double dkx = 2.0 * M_PI / Lx;
const double dky = 2.0 * M_PI / Ly;

const int    Npar1d = 256;             
const int    N      = Npar1d * Npar1d; 
const double mean_rho = double(N) / (Lx * Ly);   
const double cell_area = dx * dy;

// cosmology (Einstein-de Sitter: Omega_m = 1, flat, matter only)
const double a_init = 0.02;            // starting scale factor (z = 49)
const double a_end  = 1.0;             // end at z = 0
const int    Nsteps = 1600;
const double D_amp  = 0.05;            
const int    dump_every = 2;

const int    Nx_complex = Nx / 2 + 1;
const double N_total = double(Nx) * double(Ny);

struct Particle { double x, y, vx, vy; };

void wrap1(double& v, double L);
void wrapxy(Particle& q);

struct PMSolver {
    double*       f_space;
    fftw_complex* f_freq;
    double*       gx_buf;
    double*       gy_buf;
    fftw_complex* ghatx;
    fftw_complex* ghaty;
    fftw_plan     plan_forward;
    fftw_plan     plan_gx;
    fftw_plan     plan_gy;
};

PMSolver init_solver()
{
    PMSolver s;
    s.f_space = fftw_alloc_real(Nx * Ny);
    s.f_freq  = fftw_alloc_complex(Ny * Nx_complex);
    s.gx_buf  = fftw_alloc_real(Nx * Ny);
    s.gy_buf  = fftw_alloc_real(Nx * Ny);
    s.ghatx   = fftw_alloc_complex(Ny * Nx_complex);
    s.ghaty   = fftw_alloc_complex(Ny * Nx_complex);

    s.plan_forward = fftw_plan_dft_r2c_2d(Ny, Nx, s.f_space, s.f_freq,  FFTW_MEASURE);
    s.plan_gx      = fftw_plan_dft_c2r_2d(Ny, Nx, s.ghatx,   s.gx_buf,  FFTW_MEASURE);
    s.plan_gy      = fftw_plan_dft_c2r_2d(Ny, Nx, s.ghaty,   s.gy_buf,  FFTW_MEASURE);
    return s;
}

void free_solver(PMSolver& s)
{
    fftw_destroy_plan(s.plan_forward);
    fftw_destroy_plan(s.plan_gx);
    fftw_destroy_plan(s.plan_gy);
    fftw_free(s.f_space);
    fftw_free(s.f_freq);
    fftw_free(s.gx_buf);
    fftw_free(s.gy_buf);
    fftw_free(s.ghatx);
    fftw_free(s.ghaty);
}

std::vector<Particle> init_zeldovich(PMSolver& s)
{
    std::vector<Particle> part(N);

    int j, i, idx, p;
    double kx, ky, k2, amp, phase, re, im;
    double qx, qy, psix, psiy, fx, fy, cx, cy;
    int gi, gj, gip, gjp;
    double w00, w10, w01, w11;

    std::mt19937 rng(42);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> uphase(0.0, 2.0 * M_PI);

    // Build a random delta field directly in Fourier space (power-law P(k) ~ k^n).
    const double n_spec = -1.0;   // spectral index chosen so that there is more power at smaller scales, change to actual PS. 
    for (j = 0; j < Ny; ++j) {
        ky = ((j <= Ny / 2) ? j : (j - Ny)) * dky;
        for (i = 0; i < Nx_complex; ++i) {
            kx  = i * dkx;
            idx = j * Nx_complex + i;
            k2  = kx * kx + ky * ky;
            if (k2 == 0.0) {
                s.f_freq[idx][0] = 0.0;   // no mean mode
                s.f_freq[idx][1] = 0.0;
            } else {
                amp   = std::pow(std::sqrt(k2), 0.5 * n_spec) * gauss(rng);
                phase = uphase(rng);
                s.f_freq[idx][0] = amp * std::cos(phase);
                s.f_freq[idx][1] = amp * std::sin(phase);
            }
        }
    }

    
    for (j = 0; j < Ny; ++j) {
        ky = ((j <= Ny / 2) ? j : (j - Ny)) * dky;
        for (i = 0; i < Nx_complex; ++i) {
            kx  = i * dkx;
            idx = j * Nx_complex + i;
            k2  = kx * kx + ky * ky;
            if (k2 == 0.0) {
                re = 0.0; im = 0.0;
            } else {
                // phi_ic_hat = delta_hat / k^2 ; include 1/N_total for inverse-FFT norm
                re = s.f_freq[idx][0] / (k2 * N_total);
                im = s.f_freq[idx][1] / (k2 * N_total);
            }
            // psi = -grad phi  ->  psi_hat = -i k phi_hat  ->  (k*im, -k*re)
            s.ghatx[idx][0] =  kx * im;
            s.ghatx[idx][1] = -kx * re;
            s.ghaty[idx][0] =  ky * im;
            s.ghaty[idx][1] = -ky * re;
        }
    }

    fftw_execute(s.plan_gx);   // gx_buf now holds psi_x(q) on the mesh
    fftw_execute(s.plan_gy);   // gy_buf now holds psi_y(q) on the mesh

   
    const double pdx = Lx / Npar1d;
    const double pdy = Ly / Npar1d;
    double D_init  = a_init;
    double v_init  = std::pow(a_init, 1.5);
    for (j = 0; j < Npar1d; ++j) {
        for (i = 0; i < Npar1d; ++i) {
            p  = j * Npar1d + i;
            qx = (i + 0.5) * pdx;   
            qy = (j + 0.5) * pdy;

            // sample psi at (qx,qy) via bilinear interpolation off the mesh
            cx = qx / dx; cy = qy / dy;
            gi = (int)std::floor(cx);  gj = (int)std::floor(cy);
            fx = cx - gi;              fy = cy - gj;
            gip = (gi + 1) % Nx;       gjp = (gj + 1) % Ny;
            gi  = ((gi % Nx) + Nx) % Nx;
            gj  = ((gj % Ny) + Ny) % Ny;
            w00 = (1 - fx) * (1 - fy); w10 = fx * (1 - fy);
            w01 = (1 - fx) * fy;       w11 = fx * fy;

            psix = w00 * s.gx_buf[gj * Nx + gi]  + w10 * s.gx_buf[gj * Nx + gip]
                 + w01 * s.gx_buf[gjp * Nx + gi] + w11 * s.gx_buf[gjp * Nx + gip];
            psiy = w00 * s.gy_buf[gj * Nx + gi]  + w10 * s.gy_buf[gj * Nx + gip]
                 + w01 * s.gy_buf[gjp * Nx + gi] + w11 * s.gy_buf[gjp * Nx + gip];

            // Zel'dovich: x = q + D * psi ;  v = a^2 da/dt * D * psi
            part[p].x = qx + D_init * psix;
            part[p].y = qy + D_init * psiy;
            part[p].vx = v_init * psix;   // comoving peculiar velocity (scaled below by a-factors in kick)
            part[p].vy = v_init * psiy;
            wrapxy(part[p]);
        }
    }
    return part;
}


std::vector<double> CIC(const std::vector<Particle>& part)
{
    std::vector<double> rho(Nx * Ny, 0.0);
    double gx, gy, fx, fy, w00, w01, w10, w11, mean;
    int i, j, ip, jp, k;

    for (const auto& q : part) {
        gx = q.x / dx;  gy = q.y / dy;
        i  = (int)std::floor(gx);  j = (int)std::floor(gy);
        fx = gx - i;    fy = gy - j;
        ip = (i + 1) % Nx;  jp = (j + 1) % Ny;
        i  = ((i % Nx) + Nx) % Nx;
        j  = ((j % Ny) + Ny) % Ny;

        w00 = (1 - fx) * (1 - fy);  w10 = fx * (1 - fy);
        w01 = (1 - fx) * fy;        w11 = fx * fy;

        rho[j  * Nx + i ] += w00;
        rho[j  * Nx + ip] += w10;
        rho[jp * Nx + i ] += w01;
        rho[jp * Nx + ip] += w11;
    }

    mean = 0.0;
    for (double c : rho) mean += c;
    mean /= (Nx * Ny);

    std::vector<double> delta(Nx * Ny);
    for (k = 0; k < Nx * Ny; ++k) delta[k] = rho[k] / mean - 1.0;
    return delta;
}


std::array<std::vector<double>, 2> solve_fftw(PMSolver& s, const std::vector<double>& source, double source_factor)
{
    int j, i, idx, k;
    double kx, ky, k2, re, im, inv;

    for (k = 0; k < Nx * Ny; ++k) s.f_space[k] = source[k];

    fftw_execute(s.plan_forward);

    for (j = 0; j < Ny; ++j) {
        ky = ((j <= Ny / 2) ? j : (j - Ny)) * dky;
        for (i = 0; i < Nx_complex; ++i) {
            kx  = i * dkx;
            idx = j * Nx_complex + i;
            k2  = kx * kx + ky * ky;
            if (k2 == 0.0) {
                re = 0.0; im = 0.0;
            } else {
                inv = source_factor * (-1.0 / (k2 * N_total));
                re  = s.f_freq[idx][0] * inv;
                im  = s.f_freq[idx][1] * inv;
            }
            s.ghatx[idx][0] =  kx * im;  s.ghatx[idx][1] = -kx * re;
            s.ghaty[idx][0] =  ky * im;  s.ghaty[idx][1] = -ky * re;
        }
    }

    fftw_execute(s.plan_gx);
    fftw_execute(s.plan_gy);

    std::array<std::vector<double>, 2> g{std::vector<double>(Nx * Ny), std::vector<double>(Nx * Ny) };
    for (k = 0; k < Nx * Ny; ++k) { g[0][k] = s.gx_buf[k]; g[1][k] = s.gy_buf[k]; }
    return g;
}


std::array<std::vector<double>, 2> gather(const std::vector<Particle>& part, const std::array<std::vector<double>, 2>& g)
{
    const std::vector<double>& gx = g[0];
    const std::vector<double>& gy = g[1];
    double cx, cy, fx, fy, w00, w01, w10, w11;
    int i, j, ip, jp;
    size_t p;

    std::array<std::vector<double>, 2> acc{std::vector<double>(part.size()), std::vector<double>(part.size()) };

    for (p = 0; p < part.size(); ++p) {
        cx = part[p].x / dx;  cy = part[p].y / dy;
        i  = (int)std::floor(cx);  j = (int)std::floor(cy);
        fx = cx - i;    fy = cy - j;
        ip = (i + 1) % Nx;  jp = (j + 1) % Ny;
        i  = ((i % Nx) + Nx) % Nx;
        j  = ((j % Ny) + Ny) % Ny;

        w00 = (1 - fx) * (1 - fy);  w10 = fx * (1 - fy);
        w01 = (1 - fx) * fy;        w11 = fx * fy;

        acc[0][p] = w00 * gx[j * Nx + i]  + w10 * gx[j * Nx + ip] + w01 * gx[jp * Nx + i] + w11 * gx[jp * Nx + ip];
        acc[1][p] = w00 * gy[j * Nx + i]  + w10 * gy[j * Nx + ip] + w01 * gy[jp * Nx + i] + w11 * gy[jp * Nx + ip];
    }
    return acc;
}

std::array<double,2> energies(PMSolver& s, const std::vector<Particle>& part, const std::vector<double>& delta, double a)
{
    int j, i, idx, k;
    double kx, ky, k2, re, im, U, T, vx, vy;

    
    for (k = 0; k < Nx * Ny; ++k) s.f_space[k] = delta[k];
    fftw_execute(s.plan_forward);

    U = 0.0;
    for (j = 0; j < Ny; ++j) {
        ky = ((j <= Ny / 2) ? j : (j - Ny)) * dky;
        for (i = 0; i < Nx_complex; ++i) {
            kx  = i * dkx;
            idx = j * Nx_complex + i;
            k2  = kx * kx + ky * ky;
            if (k2 == 0.0) continue;
            re = s.f_freq[idx][0];
            im = s.f_freq[idx][1];
            double wgt = (i == 0 || i == Nx/2) ? 1.0 : 2.0;
            U += wgt * (re*re + im*im) / k2;
        }
    }
    U *= -0.5 * (1.5 / a) / (N_total * N_total);  
    T = 0.0;
    for (const auto& q : part) { vx = q.vx; vy = q.vy; T += 0.5 * (vx*vx + vy*vy); }
    T /= double(N);
    U /= double(N);   

    return { T, U };
}


void wrap1(double& v, double L) { v = std::fmod(v, L); if (v < 0) v += L; }
void wrapxy(Particle& q) { wrap1(q.x, Lx); wrap1(q.y, Ly); }


double dadt(double a) { return std::pow(a, -0.5); }

int main()
{
    PMSolver s = init_solver();
    std::vector<Particle> part = init_zeldovich(s);

    // time stepping in scale factor: linear in a from a_init to a_end
    const double da = (a_end - a_init) / Nsteps;

    int step, p;
    double a, a_half, adot, source_factor, drift_fac, kick_fac;
    std::array<std::vector<double>, 2> acc;

    std::ofstream out("output.dat");

    a = a_init;

    std::ofstream eout("energy.dat");
    eout << "# a  T  U  T+U  layzer_irvine_residual\n";
    double LI_integral, prev_aTU, cur_aTU, T, U;
    std::array<double,2> en;
    int li_first;
    LI_integral = 0.0;
    li_first = 1;
    prev_aTU = 0.0;
    double prev_a_dump;
    prev_a_dump = a_init;
    // Poisson source factor in comoving EdS: (3/2) * Omega_m / a  (Omega_m = 1, H0 = 1)
    source_factor = 1.5 / a;
    acc = gather(part, solve_fftw(s, CIC(part), source_factor));

    for (step = 0; step <= Nsteps; ++step) {

        if (step % dump_every == 0) {
            out << "# step " << step << "  a " << a << '\n';
            for (const auto& q : part) out << q.x << ' ' << q.y << '\n';
            en = energies(s, part, CIC(part), a);
            T  = en[0];
            U = en[1];
            cur_aTU = a * (2.0 * T + U);
            if (!li_first) LI_integral += T * (a - prev_a_dump);
            eout << a << ' ' << T << ' ' << U << ' ' << (T + U) << ' '  << (cur_aTU - LI_integral) << '\n';
            prev_aTU = cur_aTU;
            prev_a_dump = a;
            li_first = 0;
        }
        if (step == Nsteps) break;

        
        a_half = a + 0.5 * da;

        adot     = dadt(a);
        kick_fac = 0.5 * da / (a * adot);
        for (p = 0; p < N; ++p) {                       // half kick
            part[p].vx += kick_fac * acc[0][p];
            part[p].vy += kick_fac * acc[1][p];
        }

        adot      = dadt(a_half);
        drift_fac = da / (a_half * a_half * adot);
        for (p = 0; p < N; ++p) {                        // drift + wrap
            part[p].x += drift_fac * part[p].vx;
            part[p].y += drift_fac * part[p].vy;
            wrapxy(part[p]);
        }

        a += da;                                         // advance scale factor
        source_factor = 1.5 / a;
        acc = gather(part, solve_fftw(s, CIC(part), source_factor));

        adot     = dadt(a);
        kick_fac = 0.5 * da / (a * adot);
        for (p = 0; p < N; ++p) {                        // half kick
            part[p].vx += kick_fac * acc[0][p];
            part[p].vy += kick_fac * acc[1][p];
        }
    }

    out.close();
    eout.close();
    free_solver(s);
    std::cout << "done. final a = " << a << "\n";
    return 0;
}
