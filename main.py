import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

def main():
#loading the data from the csv file (only intrested in 1 and 3 column, which are the time and the voltage values) and selecting the ROI for the fit
    f_kHz, sigma_f, Vin, sigma_Vin, Vout, sigma_Vout = np.loadtxt("dati_passabasso.csv", delimiter=",", skiprows=1, unpack=True)
    #converting frequency from kHz to Hz
    f_Hz = f_kHz * 1e3
    sigma_f = sigma_f * 1e3

    A=Vout / Vin
    sigma_A=A * np.sqrt((sigma_Vout / Vout)**2 + (sigma_Vin / Vin)**2)
    
    #############
    #FIT SECTION#
    #############
    #defining the initial guess for the parameters A0 and ft (amplitude and cutoff frequency)
    initial_2_parameters=[0.9, 8000] #initial guess for the parameters A0 and ft

    #first fit
    firstfit_result= least_squares(residuals_2_par,
                          initial_2_parameters,
                          args=(f_Hz, A, sigma_A)
    )
    result=firstfit_result.x
    A0_fit, ft_fit = result
    print(f"A0_fit = {A0_fit:.3f}")
    print(f"ft_fit = {ft_fit:.3f} Hz")
    #model values for the fit
    A_model_2 = model_2_par(f_Hz, A0_fit, ft_fit)
    #residuals for the fit
    residuals_2 = A - A_model_2
    
    ##############
    #BODE SECTION#
    ##############

    # modulo in dB
    A_dB = 20 * np.log10(A)

    # incertezza su A_dB
    sigma_A_dB = 20 / np.log(10) * (sigma_A / A)

    # variabile logaritmica
    logf = np.log10(f_Hz)

    # scegliamo solo la regione ad alta frequenza
    # puoi provare anche 50e3 invece di 25e3
    mask_bode = f_Hz >= 25e3

    logf_bode = logf[mask_bode]
    A_dB_bode = A_dB[mask_bode]
    sigma_A_dB_bode = sigma_A_dB[mask_bode]

    # =========================
    # BODE 1: pendenza fissata a -20
    # y = -20 log10(f) + q
    # =========================

    def residuals_bode_fixed(q, logf, A_dB, sigma_A_dB):
        model = -20 * logf + q[0]
        return (A_dB - model) / sigma_A_dB

    initial_q = [20 * np.log10(ft_fit)]

    bode_fixed_result = least_squares(
        residuals_bode_fixed,
        initial_q,
        args=(logf_bode, A_dB_bode, sigma_A_dB_bode)
    )

    q_fixed = bode_fixed_result.x[0]

    ft_bode_fixed = 10**(q_fixed / 20)

    res_bode_fixed = bode_fixed_result.fun
    chi2_bode_fixed = np.sum(res_bode_fixed**2)
    nu_bode_fixed = len(A_dB_bode) - 1
    chi2_bode_fixed_red = chi2_bode_fixed / nu_bode_fixed

    J_fixed = bode_fixed_result.jac
    cov_fixed = np.linalg.inv(J_fixed.T @ J_fixed)
    sigma_q_fixed = np.sqrt(cov_fixed[0, 0])

    sigma_ft_bode_fixed = np.log(10) / 20 * ft_bode_fixed * sigma_q_fixed

    print("\n===== BODE: PENDENZA FISSATA =====")
    print(f"q = {q_fixed:.3f} ± {sigma_q_fixed:.3f} dB")
    print(f"ft_Bode_fixed = {ft_bode_fixed:.2f} ± {sigma_ft_bode_fixed:.2f} Hz")
    print(f"chi2 = {chi2_bode_fixed:.3f}")
    print(f"nu = {nu_bode_fixed}")
    print(f"chi2_red = {chi2_bode_fixed_red:.3f}")

    # =========================
    # BODE 2: pendenza libera
    # y = m log10(f) + q
    # =========================

    def model_bode_free(logf, m, q):
        return m * logf + q

    def residuals_bode_free(params, logf, A_dB, sigma_A_dB):
        m, q = params
        return (A_dB - model_bode_free(logf, m, q)) / sigma_A_dB

    initial_mq = [-20, 20 * np.log10(ft_fit)]

    bode_free_result = least_squares(
        residuals_bode_free,
        initial_mq,
        args=(logf_bode, A_dB_bode, sigma_A_dB_bode)
    )

    m_free, q_free = bode_free_result.x

    ft_bode_free = 10**(-q_free / m_free)

    res_bode_free = bode_free_result.fun
    chi2_bode_free = np.sum(res_bode_free**2)
    nu_bode_free = len(A_dB_bode) - 2
    chi2_bode_free_red = chi2_bode_free / nu_bode_free

    J_free = bode_free_result.jac
    cov_free = np.linalg.inv(J_free.T @ J_free)

    sigma_m_free, sigma_q_free = np.sqrt(np.diag(cov_free))

    # propagazione incertezza su log10(ft) = -q/m
    dlogft_dm = q_free / m_free**2
    dlogft_dq = -1 / m_free

    sigma_logft = np.sqrt(
        dlogft_dm**2 * cov_free[0, 0]
        + dlogft_dq**2 * cov_free[1, 1]
        + 2 * dlogft_dm * dlogft_dq * cov_free[0, 1]
    )

    sigma_ft_bode_free = np.log(10) * ft_bode_free * sigma_logft

    print("\n===== BODE: PENDENZA LIBERA =====")
    print(f"m = {m_free:.3f} ± {sigma_m_free:.3f} dB/decade")
    print(f"q = {q_free:.3f} ± {sigma_q_free:.3f} dB")
    print(f"ft_Bode_free = {ft_bode_free:.2f} ± {sigma_ft_bode_free:.2f} Hz")
    print(f"chi2 = {chi2_bode_free:.3f}")
    print(f"nu = {nu_bode_free}")
    print(f"chi2_red = {chi2_bode_free_red:.3f}")








    #####################
    # STATISTICS SECTION#
    #####################    
    #chi2 for the fit
    chi2_2 = np.sum((residuals_2 / sigma_A)**2)
    #degrees of freedom for the fit
    N_2 = len(A)
    nu_2 = N_2 - 2
    #chi2 reduced for the fit
    chi2_2_red = chi2_2 / nu_2
    print(f"chi2_2 = {chi2_2:.3f}")
    print(f"nu_2 = {nu_2}")
    print(f"chi2_2 reduced = {chi2_2_red:.3f}")

        ##############
    #PLOT SECTION#
    ##############

    # points for smooth curves
    f_plot = np.logspace(np.log10(min(f_Hz)), np.log10(max(f_Hz)), 1000)

    # =========================
    # 1) NORMAL NON-LINEAR FIT
    # =========================

    plt.figure(figsize=(7, 5))

    plt.errorbar(
        f_Hz,
        A,
        yerr=sigma_A,
        fmt='o',
        capsize=3,
        label='Dati sperimentali'
    )

    plt.plot(
        f_plot,
        model_2_par(f_plot, A0_fit, ft_fit),
        label='Fit non lineare'
    )

    plt.xscale('log')
    plt.xlabel("f [Hz]")
    plt.ylabel(r"$A = V_{out}/V_{in}$")
    plt.title("Fit non lineare passa-basso")
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.show()

       ########################
    # BODE LINEAR FIT PLOT #
    ########################

    logf_plot = np.linspace(np.min(logf), np.max(logf), 1000)
    f_plot_bode = 10**logf_plot

    # rette dei due fit Bode
    bode_fixed_plot = -20 * logf_plot + q_fixed
    bode_free_plot = m_free * logf_plot + q_free

    plt.figure(figsize=(8, 5))

    # tutti i dati
    plt.errorbar(
        f_Hz,
        A_dB,
        yerr=sigma_A_dB,
        fmt='o',
        capsize=3,
        label='Dati sperimentali'
    )

    # evidenzio i punti usati nel fit Bode
    plt.errorbar(
        f_Hz[mask_bode],
        A_dB[mask_bode],
        yerr=sigma_A_dB[mask_bode],
        fmt='s',
        capsize=3,
        label='Punti usati nel fit Bode'
    )

    # fit con pendenza fissata
    plt.plot(
        f_plot_bode,
        bode_fixed_plot,
        linestyle='--',
        label=r'Fit Bode: $m=-20$ dB/dec'
    )

    # fit con pendenza libera
    plt.plot(
        f_plot_bode,
        bode_free_plot,
        linestyle='-.',
        label=fr'Fit Bode: $m={m_free:.2f}$ dB/dec'
    )

    # linea A = 1, cioè 0 dB
    plt.axhline(
        0,
        linestyle=':',
        label=r'$A=1$'
    )

    # frequenze di taglio stimate dai due metodi
    plt.axvline(
        ft_bode_fixed,
        linestyle=':',
        label=fr'$f_t$ Bode fixed = {ft_bode_fixed:.0f} Hz'
    )

    plt.axvline(
        ft_bode_free,
        linestyle=':',
        label=fr'$f_t$ Bode free = {ft_bode_free:.0f} Hz'
    )

    plt.xscale('log')
    plt.xlabel("f [Hz]")
    plt.ylabel(r"$20\log_{10}(A)$ [dB]")
    plt.title("Diagramma di Bode con fit lineari")
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.show()



###############
#FIT FUNCTIONS#
###############

def model_2_par(f, A0, ft):
    return A0 / np.sqrt(1 + (f / ft)**2)

def residuals_2_par(params, f, A, sigma_A):
    A0, ft = params
    return (A - model_2_par(f, A0, ft)) / sigma_A


if __name__ == "__main__":
    main()