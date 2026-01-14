import numpy as np

def add_rician_noise(img, sigma):

    noise_r = np.random.normal(0, sigma, img.shape)
    noise_i = np.random.normal(0, sigma, img.shape)

    return (img.real + noise_r) + 1j * (img.imag + noise_i)
