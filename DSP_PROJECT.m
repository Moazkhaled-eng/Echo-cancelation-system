%% =========================================================
%  ECE335 — Project 3: LMS Adaptive Echo Cancellation
%  Student : Moaz Khaled Ibrahim
%  Course  : ECE335 — Digital Signal Processing
%  =========================================================
%  IMPORTANT: Run this script section by section (Ctrl+Enter)
%  All adaptive filters are implemented from scratch.
%  No dsp.LMSFilter or any toolbox adaptive object is used.
%% =========================================================

clc; clear; close all;

%% =========================================================
%  SECTION 1 — ECHO SCENARIO SIMULATION (Task 1)
%  ---------------------------------------------------------
%  We simulate a speakerphone environment:
%    x[n] = far-end speech (signal played by loudspeaker)
%    h[n] = acoustic echo path (room impulse response)
%    d[n] = microphone signal = x[n] convolved with h[n]
%           (this is the "desired" signal the LMS tries to model)
%% =========================================================

fprintf('=== Task 1: Echo Scenario Simulation ===\n');

% --- Signal parameters ---
fs     = 8000;           % Sampling frequency (Hz)
dur    = 3;              % Duration of speech signal (seconds)
N      = fs * dur;       % Total number of samples

% --- Generate far-end speech signal x[n] ---
% We use MATLAB's built-in 'mtlb' speech signal (8 kHz, ~9000 samples).
% If 'mtlb' is not available, a synthetic chirp is used as a fallback.
try
    load mtlb;           % loads 'mtlb' variable (speech) and 'Fs'
    x = mtlb;
    fs = Fs;
    N  = length(x);
    fprintf('Loaded built-in mtlb speech signal (%d samples @ %d Hz)\n', N, fs);
catch
    fprintf('mtlb signal not found. Using synthetic chirp signal.\n');
    t  = (0:N-1)' / fs;
    x  = chirp(t, 100, dur, 3000);   % frequency-swept sine (100→3000 Hz)
end

% Normalize x[n] to unit variance for stable LMS bounds
x = x / std(x);
x = x(:);               % ensure column vector

% --- Create synthetic echo path h[n] ---
% We design a 64-tap FIR low-pass filter to represent the room impulse
% response. A real room impulse response has early reflections followed
% by an exponential decay — we approximate this behaviour.
M_true = 64;                          % true echo path length (taps)
rng(42);                              % fix random seed for reproducibility
h = fir1(M_true-1, 0.4);             % 64-tap LPF as a proxy for room IR
h = h(:);                             % column vector

% Optional: add exponential decay to make it more realistic
decay  = exp(-0.05 * (0:M_true-1))';
h      = h .* decay;
h      = h / norm(h);                 % normalize echo path energy to 1

% --- Compute microphone signal d[n] = x[n] * h[n] ---
% conv() performs linear convolution. The microphone picks up the
% echo (d[n]) which is the far-end speech filtered by the room.
d_full = conv(x, h);                  % full convolution
d      = d_full(1:N);                 % keep same length as x[n]

% --- Plot the echo path impulse response ---
figure('Name','Echo Path h[n]','NumberTitle','off');
stem(0:M_true-1, h, 'filled', 'Color', [0 0.45 0.74]);
title('True Acoustic Echo Path  h[n]  (64-tap FIR)');
xlabel('Tap Index  n'); ylabel('Amplitude');
grid on; legend('h[n] — true echo path');

fprintf('Echo path h[n]: length = %d taps\n', M_true);
fprintf('Signal x[n]  : %d samples, variance = %.4f\n', N, var(x));

%% =========================================================
%  SECTION 2 — LMS IMPLEMENTATION FROM SCRATCH (Task 2)
%  ---------------------------------------------------------
%  The LMS update equations are:
%
%    y[n]    = w^T[n] · x_vec[n]       (filter output / echo estimate)
%    e[n]    = d[n] − y[n]             (residual error)
%    w[n+1]  = w[n] + μ · e[n] · x_vec[n]   (weight update)
%
%  where x_vec[n] = [x[n], x[n-1], …, x[n-M+1]]^T  is the input vector.
%% =========================================================

fprintf('\n=== Task 2: LMS Implementation ===\n');

% This function implements LMS from scratch (defined at end of file).
% We call it here with the near-optimal step size and M = M_true.

M_lms   = M_true;        % filter length matches true echo path
mu_opt  = 0.01;          % near-optimal step size (chosen from Task 3)

[e_lms, w_lms, mse_lms] = lms_filter(x, d, M_lms, mu_opt);

fprintf('LMS completed. Final MSE = %.4f dB\n', ...
        10*log10(mean(e_lms(end-100:end).^2)));

%% =========================================================
%  SECTION 3 — STEP SIZE ANALYSIS (Task 3)
%  ---------------------------------------------------------
%  Theoretical stability bound:   μ < 2 / (M · E[x²])
%
%  We test four step sizes:
%    mu(1) — too small  → very slow convergence
%    mu(2) — near optimal
%    mu(3) — near stability boundary
%    mu(4) — above bound → divergence
%% =========================================================

fprintf('\n=== Task 3: Step-Size Analysis ===\n');

% --- Compute theoretical stability bound ---
Ex2       = mean(x.^2);              % estimated E[x²]
mu_bound  = 2 / (M_lms * Ex2);      % theoretical upper limit
fprintf('E[x²] = %.4f  →  Stability bound: μ < %.6f\n', Ex2, mu_bound);

% --- Define four test step sizes ---
mu_values = [ mu_bound * 0.01, ...   % 1) very small  → slow
              mu_bound * 0.10, ...   % 2) near optimal
              mu_bound * 0.90, ...   % 3) near boundary → noisy steady state
              mu_bound * 1.50 ];     % 4) above bound  → divergence

labels = {'Too Small (\mu=0.01·bound)', ...
          'Near Optimal (\mu=0.10·bound)', ...
          'Near Boundary (\mu=0.90·bound)', ...
          'Diverging (\mu=1.50·bound)'};
colors = {[0 0.45 0.74], [0.47 0.67 0.19], [0.85 0.33 0.10], [0.64 0.08 0.18]};

% --- Run LMS for each μ and collect MSE curves ---
figure('Name','Task 3 — Learning Curves','NumberTitle','off');
hold on;
mse_curves = cell(4,1);

for k = 1:4
    [e_k, ~, ~] = lms_filter(x, d, M_lms, mu_values(k));
    % Smooth MSE using a moving average (window = 200 samples)
    mse_k = movmean(e_k.^2, 200);
    mse_db = 10*log10(mse_k + 1e-12);   % convert to dB (avoid log(0))
    mse_curves{k} = mse_db;
    plot(mse_db, 'Color', colors{k}, 'LineWidth', 1.5, 'DisplayName', labels{k});
    fprintf('  μ = %.6f  |  Final MSE = %.2f dB\n', mu_values(k), mse_db(end));
end

% Mark the near-optimal μ used later
xline(0, 'k--', 'LineWidth', 0.5);   % just for formatting
title('Figure 1 — Learning Curves for Different Step Sizes  μ');
xlabel('Iteration  n'); ylabel('MSE  (dB)');
legend('Location','northeast'); grid on;
ylim([-60 30]);
hold off;

%% =========================================================
%  SECTION 4 — FILTER LENGTH STUDY (Task 4)
%  ---------------------------------------------------------
%  We repeat LMS with the near-optimal μ for three filter lengths:
%    M = 16  (under-modelled — too few taps)
%    M = 64  (matched — same as true path length)
%    M = 256 (over-modelled — unnecessary extra taps)
%% =========================================================

fprintf('\n=== Task 4: Filter Length Study ===\n');

M_values   = [16, 64, 256];
echo_red   = zeros(1, 3);     % steady-state echo reduction in dB
colors_M   = {[0 0.45 0.74], [0.47 0.67 0.19], [0.85 0.33 0.10]};

figure('Name','Task 4 — Learning Curves vs M','NumberTitle','off');
hold on;

for k = 1:3
    M_k  = M_values(k);
    % Use a μ scaled to the stability bound for each M
    mu_k = 0.10 * 2 / (M_k * Ex2);
    [e_k, ~, ~] = lms_filter(x, d, M_k, mu_k);

    % Echo reduction: compare power of d[n] with power of e[n] at steady state
    idx_ss    = round(0.7*N):N;          % last 30% = steady state
    echo_red(k) = 20*log10( norm(d(idx_ss)) / (norm(e_k(idx_ss)) + 1e-12) );

    mse_db = 10*log10(movmean(e_k.^2, 200) + 1e-12);
    plot(mse_db, 'Color', colors_M{k}, 'LineWidth', 1.5, ...
         'DisplayName', sprintf('M = %d  (Echo Red = %.1f dB)', M_k, echo_red(k)));
    fprintf('  M = %3d | μ = %.6f | Echo Reduction = %.2f dB\n', M_k, mu_k, echo_red(k));
end

title('Figure 4 — Learning Curves for Different Filter Lengths  M');
xlabel('Iteration  n'); ylabel('MSE  (dB)');
legend('Location','northeast'); grid on;
hold off;

% --- Plot echo reduction vs M (Figure 3) ---
figure('Name','Task 4 — Echo Reduction vs M','NumberTitle','off');
bar(M_values, echo_red, 0.5, 'FaceColor',[0 0.45 0.74]);
title('Figure 3 — Steady-State Echo Reduction vs Filter Length  M');
xlabel('Filter Length  M  (taps)'); ylabel('Echo Reduction  (dB)');
xticks(M_values); grid on;
text(M_values, echo_red + 0.5, ...
     arrayfun(@(v) sprintf('%.1f dB',v), echo_red,'UniformOutput',false), ...
     'HorizontalAlignment','center','FontWeight','bold');

%% =========================================================
%  SECTION 5 — SYSTEM IDENTIFICATION (Task 5)
%  ---------------------------------------------------------
%  After convergence, we compare the estimated weight vector ŵ
%  with the true echo path h[n].
%  Normalized misalignment (dB) = 10·log10( ||h - ŵ||² / ||h||² )
%% =========================================================

fprintf('\n=== Task 5: System Identification ===\n');

% Re-run LMS with M = 64 and near-optimal μ to get converged weights
[e_id, w_id, ~] = lms_filter(x, d, M_true, mu_values(2));

% w_id contains weights at every iteration; take the last set
w_conv = w_id(:, end);           % converged weight vector  (64×1)

% --- Normalized misalignment ---
misalign = norm(h - w_conv)^2 / norm(h)^2;
misalign_dB = 10*log10(misalign + 1e-12);
fprintf('  Normalized Misalignment = %.2f dB\n', misalign_dB);

% --- Stem plot overlay (Figure 2) ---
figure('Name','Task 5 — System Identification','NumberTitle','off');
stem(0:M_true-1, h, 'filled', 'Color',[0 0.45 0.74], ...
     'DisplayName','True  h[n]'); hold on;
stem(0:M_true-1, w_conv, 'Color',[0.85 0.33 0.10], 'Marker','x', ...
     'LineWidth',1.2, 'DisplayName','Estimated  \hat{w}[n]');
title(sprintf('Figure 2 — System Identification  |  Misalignment = %.2f dB', misalign_dB));
xlabel('Tap Index  n'); ylabel('Coefficient Value');
legend('Location','northeast'); grid on; hold off;

%% =========================================================
%  SECTION 6 — NLMS IMPLEMENTATION (Task 6)
%  ---------------------------------------------------------
%  The Normalized LMS step size adapts to the input power:
%
%    μ_eff[n] = μ / ( ε + ||x_vec[n]||² )
%
%  This makes NLMS robust to input power variations and often
%  converges faster than standard LMS.
%% =========================================================

fprintf('\n=== Task 6: NLMS Implementation ===\n');

mu_nlms   = 0.5;         % NLMS step size (in range (0,2) for stability)
eps_nlms  = 1e-4;        % small constant to prevent division by zero

[e_nlms, w_nlms, ~] = nlms_filter(x, d, M_true, mu_nlms, eps_nlms);

fprintf('  NLMS completed. Final MSE = %.4f dB\n', ...
        10*log10(mean(e_nlms(end-100:end).^2)));

% --- Figure 5: LMS vs NLMS Learning Curves ---
figure('Name','Task 6 — LMS vs NLMS','NumberTitle','off');
mse_lms_db  = 10*log10(movmean(e_lms.^2,  200) + 1e-12);
mse_nlms_db = 10*log10(movmean(e_nlms.^2, 200) + 1e-12);
plot(mse_lms_db,  'Color',[0 0.45 0.74], 'LineWidth',1.5, 'DisplayName','LMS');
hold on;
plot(mse_nlms_db, 'Color',[0.85 0.33 0.10], 'LineWidth',1.5, 'DisplayName','NLMS');
title('Figure 5 — LMS vs NLMS Learning Curves');
xlabel('Iteration  n'); ylabel('MSE  (dB)');
legend('Location','northeast'); grid on; hold off;

%% =========================================================
%  SECTION 7 — PERFORMANCE EVALUATION (Task 7)
%  ---------------------------------------------------------
%  Echo Reduction = 20·log10( ||d|| / ||e|| )
%  SNR of residual = 10·log10( signal_power / noise_power )
%% =========================================================

fprintf('\n=== Task 7: Performance Evaluation ===\n');

% --- Echo Reduction ---
ER_lms  = 20*log10( norm(d) / (norm(e_lms)  + 1e-12) );
ER_nlms = 20*log10( norm(d) / (norm(e_nlms) + 1e-12) );
fprintf('  Echo Reduction — LMS  : %.2f dB\n', ER_lms);
fprintf('  Echo Reduction — NLMS : %.2f dB\n', ER_nlms);

% --- SNR of residual ---
% We treat the residual e[n] as the "near-end" signal (desired)
% and any remaining echo as noise. Here we use a simplified SNR.
% In a real scenario the near-end speech would be added separately.
signal_power = var(d);
noise_lms    = var(e_lms);
noise_nlms   = var(e_nlms);
SNR_lms      = 10*log10(signal_power / (noise_lms  + 1e-12));
SNR_nlms     = 10*log10(signal_power / (noise_nlms + 1e-12));
fprintf('  SNR Improvement — LMS  : %.2f dB\n', SNR_lms);
fprintf('  SNR Improvement — NLMS : %.2f dB\n', SNR_nlms);

% --- Figure 6: Spectrogram before and after cancellation ---
figure('Name','Task 7 — Spectrogram','NumberTitle','off');
win = 256; ovlp = 128; nfft = 512;

subplot(2,1,1);
spectrogram(d, win, ovlp, nfft, fs, 'yaxis');
title('Spectrogram — Microphone Signal BEFORE Cancellation  d[n]');
colorbar; clim([-80 0]);

subplot(2,1,2);
spectrogram(e_lms, win, ovlp, nfft, fs, 'yaxis');
title('Spectrogram — Residual Signal AFTER LMS Cancellation  e[n]');
colorbar; clim([-80 0]);

% --- Audio Playback ---
fprintf('\n--- Audio Playback ---\n');
fprintf('Playing microphone signal WITH echo (d[n])...\n');
soundsc(d, fs); pause(length(d)/fs + 1);

fprintf('Playing LMS residual (echo cancelled)...\n');
soundsc(e_lms, fs); pause(length(e_lms)/fs + 1);

fprintf('Playing NLMS residual (echo cancelled)...\n');
soundsc(e_nlms, fs); pause(length(e_nlms)/fs + 1);

%% =========================================================
%  SUMMARY TABLE
%% =========================================================
fprintf('\n========== FINAL PERFORMANCE SUMMARY ==========\n');
fprintf('%-30s %10s %10s\n', 'Metric', 'LMS', 'NLMS');
fprintf('%s\n', repmat('-',1,52));
fprintf('%-30s %10.2f %10.2f\n', 'Echo Reduction (dB)', ER_lms, ER_nlms);
fprintf('%-30s %10.2f %10.2f\n', 'SNR Improvement (dB)', SNR_lms, SNR_nlms);
fprintf('%-30s %10.2f %10s\n', 'Misalignment (dB)', misalign_dB, '---');
fprintf('================================================\n');


%% =========================================================
%  LOCAL FUNCTION DEFINITIONS
%  (Place these at the end of the script file)
%% =========================================================

% ---------------------------------------------------------
%  lms_filter — Standard LMS adaptive filter
%  Inputs:
%    x   : input signal vector  (far-end speech)
%    d   : desired signal vector (microphone with echo)
%    M   : filter length (number of taps)
%    mu  : step size
%  Outputs:
%    e   : error signal (residual echo after cancellation)
%    W   : weight matrix [M × N] — weights at each sample
%    mse : instantaneous squared error at each sample
% ---------------------------------------------------------
function [e, W, mse] = lms_filter(x, d, M, mu)
    N = length(x);
    w = zeros(M, 1);      % initialise weights to zero
    e   = zeros(N, 1);    % error signal
    W   = zeros(M, N);    % store weights at each step
    mse = zeros(N, 1);    % instantaneous squared error

    % Pad x with M-1 zeros at the beginning so the first window is valid
    x_pad = [zeros(M-1, 1); x];

    for n = 1:N
        % Extract the input vector: x_vec = [x[n], x[n-1], ..., x[n-M+1]]
        x_vec = x_pad(n + M - 1 : -1 : n);   % M×1 vector

        % Filter output: estimated echo
        y = w' * x_vec;

        % Error: difference between microphone signal and echo estimate
        e(n) = d(n) - y;

        % LMS weight update: w[n+1] = w[n] + μ · e[n] · x_vec[n]
        w = w + mu * e(n) * x_vec;

        % Store results
        W(:, n) = w;
        mse(n)  = e(n)^2;
    end
end

% ---------------------------------------------------------
%  nlms_filter — Normalized LMS adaptive filter
%  Same interface as lms_filter.
%  The effective step size is normalised by input power:
%    μ_eff[n] = μ / (ε + ||x_vec[n]||²)
% ---------------------------------------------------------
function [e, W, mse] = nlms_filter(x, d, M, mu, eps)
    N = length(x);
    w = zeros(M, 1);
    e   = zeros(N, 1);
    W   = zeros(M, N);
    mse = zeros(N, 1);

    x_pad = [zeros(M-1, 1); x];

    for n = 1:N
        x_vec = x_pad(n + M - 1 : -1 : n);

        y    = w' * x_vec;
        e(n) = d(n) - y;

        % Normalised step size — adapts to instantaneous input power
        mu_eff = mu / (eps + x_vec' * x_vec);

        % NLMS weight update
        w = w + mu_eff * e(n) * x_vec;

        W(:, n) = w;
        mse(n)  = e(n)^2;
    end
end   