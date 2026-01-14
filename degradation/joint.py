from degradation.blur import low_resolution
from degradation.noise import add_rician_noise

def joint_degradation(img, scale_factor, sigma):
    img_lr = low_resolution(img, scale_factor)
    img_joint = add_rician_noise(img_lr, sigma)
    return img_joint
