import numpy as np

def fft2c(img):

    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img))
    )

def ifft2c(kspace):

    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kspace))
    )
