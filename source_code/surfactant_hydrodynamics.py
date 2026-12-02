import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq, dst, idst, dct, idct
from scipy.ndimage import zoom

################
# Main program #
################

gammadot = 0.01

SAVE = 0
if SAVE:
    os.makedirs('data', exist_ok=True)

# Domain
Nx, Ny = 256, 256
dx = 0.5
Lx, Ly = Nx*dx, Ny*dx
x = np.arange(0, Nx)*dx
y = (np.arange(0, Ny) + 0.5)*dx  # walls at y=0 and y=Ly
Y, X = np.meshgrid(y, x)

# Wavenumbers for FFT (x) and mixed DCT/DST (y)
kx = 2*np.pi*fftfreq(Nx, d=dx)
ky = np.pi*np.arange(1, Ny)/Ly  # modes common to both transforms
KY, KX = np.meshgrid(ky, kx)
K2 = KX**2 + KY**2

# Parameters
alpha = 1.0
mobility = 0.1
viscosity = 1.0
dt = 0.001
steps = 400000
xi = 1.0  # interfacial width
sigma0 = 2.0*alpha/3.0  # surface tension

R = 10.0  # droplet radius

friction_t = 1.0  # translational friction
friction_r = 1.0  # rotational friction
shape = 1.0       # Bretherton constant
epsilon = 1.0
c0 = 0.0

# Initial condition
phi = np.tanh((R - np.sqrt((X - 0.5*Lx)**2 + (Y - 0.5*Ly)**2)) / xi)
ux = np.zeros((Nx, Ny))
uy = np.zeros((Nx, Ny))
c = c0*np.ones((Nx, Ny))
px = np.zeros((Nx, Ny))
py = np.zeros((Nx, Ny))

def calculate_deformation(phi, dx):
    # Interpolate the interface before measuring the droplet shape
    refinement = 8
    phi_fine = zoom(phi, refinement, order=1, mode='nearest', grid_mode=True)
    dx_fine = dx/refinement

    # Calculate long axis a and short axis b from the moment of inertia
    phi_mask = phi_fine > 0
    coords = np.argwhere(phi_mask)

    if coords.size == 0:
        return 0.0, 0.0

    x_mean, y_mean = coords.mean(axis=0)
    Dx = (coords[:, 0] - x_mean) * dx_fine
    Dy = (coords[:, 1] - y_mean) * dx_fine

    Ixx = np.mean(Dy**2)
    Iyy = np.mean(Dx**2)
    Ixy = -np.mean(Dx * Dy)

    I = np.array([[Ixx, Ixy], [Ixy, Iyy]])
    eigvals = np.linalg.eigvalsh(I)

    a = 2*np.sqrt(eigvals[1])
    b = 2*np.sqrt(eigvals[0])

    # Calculate deformation
    D = (a - b)/(a + b) if a + b > 0 else 0.0

    # Calculate area-equivalent droplet radius
    area = np.sum(phi_mask)*dx_fine**2
    R_avg = np.sqrt(area/np.pi)

    return D, R_avg

def calculate_derivative(q, type, negative, wall_gradient=None):
	if negative:
		factor = -1.0
	else:
		factor = 1.0	
	
	# make padded array to add extra layers on each 4 sides of q
	Q = np.zeros((Nx+2, Ny+2))
	Q[1:-1,1:-1] = q
	Q[1:-1,0] = q[:,0]*factor     # ghost point at y=-dx/2
	Q[1:-1,-1] = q[:,-1]*factor   # ghost point at y=Ly+dx/2
	
	# For the tangential advective current, include the linear shear in the ghost points
	if wall_gradient is not None:
		Q[1:-1,0] -= dx*wall_gradient[:,0]
		Q[1:-1,-1] += dx*wall_gradient[:,-1]
	
	Q[0,:] = Q[-2,:]  # periodic boundary condition at x=0 and x=Lx
	Q[-1,:] = Q[1,:]	

	if type == 'laplacian':
		laplacian = (    Q[0:-2,2:]   +  4.0*Q[1:-1,2:]   +     Q[2:,2:]) \
				  + (4.0*Q[0:-2,1:-1] - 20.0*Q[1:-1,1:-1] + 4.0*Q[2:,1:-1]) \
				  + (    Q[0:-2,0:-2] +  4.0*Q[1:-1,0:-2] +     Q[2:,0:-2])
		laplacian = laplacian/(6.0*dx*dx)
		
		return laplacian

	if type == 'wrt_x':
		dqdx = (    Q[2:,2:]   -     Q[0:-2,2:]) \
			 + (4.0*Q[2:,1:-1] - 4.0*Q[0:-2,1:-1]) \
			 + (    Q[2:,0:-2] -     Q[0:-2,0:-2])
		dqdx = dqdx/(12.0*dx)
		
		return dqdx

	if type == 'wrt_y':
		dqdy = (    Q[2:,2:]   -     Q[2:,0:-2]) \
			 + (4.0*Q[1:-1,2:] - 4.0*Q[1:-1,0:-2]) \
			 + (    Q[0:-2,2:] -     Q[0:-2,0:-2])
		dqdy = dqdy/(12.0*dx)	
		
		return dqdy

def laplacian(f):
    d2f_dx2 = (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2
    d2f_dy2 = (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dx**2

    return d2f_dx2 + d2f_dy2

# For the velocity field (free-slip and impermeable BC in y)
# ux and fx: cosine transform along y and FFT along x
# uy and fy: sine transform along y and FFT along x
def fft_dct2(f):
    return dct(fft(f, axis=0), type=2, axis=1, norm='ortho')

def ifft_idct2(f_tilde):
    return idct(ifft(f_tilde, axis=0).real, type=2, axis=1, norm='ortho')

def fft_dst2(f):
    return dst(fft(f, axis=0), type=2, axis=1, norm='ortho')

def ifft_idst2(f_tilde):
    return idst(ifft(f_tilde, axis=0).real, type=2, axis=1, norm='ortho')

# Calculate the incompressible Stokes flow
def calculate_velocity(fx, fy, gammadot):
    # DCT has m=0,...,Ny-1 and DST has m=1,...,Ny
    # Keep the common wall-normal modes m=1,...,Ny-1
    fx_tilde = fft_dct2(fx)[:,1:]
    fy_tilde = fft_dst2(fy)[:,:-1]

    ux_tilde = np.zeros((Nx, Ny), dtype=complex)
    uy_tilde = np.zeros((Nx, Ny), dtype=complex)

    ux_tilde[:,1:] = (KY**2*fx_tilde + 1j*KX*KY*fy_tilde)/(viscosity*K2**2)
    uy_tilde[:,:-1] = (-1j*KX*KY*fx_tilde + KX**2*fy_tilde)/(viscosity*K2**2)

    # ux_tilde[:,0] = 0 from incompressibility for kx != 0
    # ux_tilde[0,0] = 0 fixes the mean velocity (requires zero net fx)
    # The unpaired highest sine mode is also zero

    # Remove the x Nyquist mode to keep the Fourier derivatives real
    if Nx % 2 == 0:
        ux_tilde[Nx//2,:] = 0.0
        uy_tilde[Nx//2,:] = 0.0

    ux = ifft_idct2(ux_tilde) + gammadot*(y - Ly/2)
    uy = ifft_idst2(uy_tilde)

    return ux, uy

# Update scalar field, concentration, polarization and velocity fields
def update(gammadot):
    global phi, ux, uy, c, px, py

    dphidx = calculate_derivative(phi, 'wrt_x', 0)
    dphidy = calculate_derivative(phi, 'wrt_y', 0)
    dcdx = calculate_derivative(c, 'wrt_x', 0)
    dcdy = calculate_derivative(c, 'wrt_y', 0)
    div_cp = calculate_derivative(c*px, 'wrt_x', 0) + calculate_derivative(c*py, 'wrt_y', 1)
    lap_phi = calculate_derivative(phi, 'laplacian', 0)

    # Functional derivatives (d = 2, k_B T = 1)
    # muc does not include log(c); the ideal term is treated separately
    mu = -alpha*phi + alpha*phi**3 - 0.5*alpha*lap_phi - epsilon*div_cp
    muc = px*px + py*py + epsilon*(px*dphidx + py*dphidy)
    hx = 2.0*c*px + epsilon*c*dphidx
    hy = 2.0*c*py + epsilon*c*dphidy

    dmucdx = calculate_derivative(muc, 'wrt_x', 0)
    dmucdy = calculate_derivative(muc, 'wrt_y', 0)

    # Force from chemical potential gradients: -c grad(log(c)) = -grad(c)
    fx = -phi*calculate_derivative(mu, 'wrt_x', 0) - c*dmucdx - dcdx
    fy = -phi*calculate_derivative(mu, 'wrt_y', 0) - c*dmucdy - dcdy
    fx += -px*calculate_derivative(hx, 'wrt_x', 0) - py*calculate_derivative(hy, 'wrt_x', 1)
    fy += -px*calculate_derivative(hx, 'wrt_y', 0) - py*calculate_derivative(hy, 'wrt_y', 1)

    # Polarization stress (px and hx are even; py and hy are odd at the walls)
    sigma_xx = 0.5*shape*px*hx
    sigma_yy = 0.5*shape*py*hy
    sigma_xy = 0.25*shape*(px*hy + py*hx) - 0.5*(px*hy - py*hx)
    sigma_yx = 0.25*shape*(py*hx + px*hy) - 0.5*(py*hx - px*hy)

    fx += calculate_derivative(sigma_xx, 'wrt_x', 0) + calculate_derivative(sigma_xy, 'wrt_y', 1)
    fy += calculate_derivative(sigma_yx, 'wrt_x', 1) + calculate_derivative(sigma_yy, 'wrt_y', 0)

    # Incompressible Stokes solution with imposed wall shear stress
    ux, uy = calculate_velocity(fx, fy, gammadot)

    # Update c: advection, ideal diffusion and surfactant drift
    lap_c = calculate_derivative(c, 'laplacian', 0)
    Jadv_x = c*ux
    Jadv_y = c*uy
    Jdiff_x = -c*dmucdx
    Jdiff_y = -c*dmucdy

    c -= dt * (calculate_derivative(Jadv_x, 'wrt_x', 0, gammadot*c)
               + calculate_derivative(Jadv_y, 'wrt_y', 1))
    c += dt * lap_c/friction_t
    c -= dt * (calculate_derivative(Jdiff_x, 'wrt_x', 0)
               + calculate_derivative(Jdiff_y, 'wrt_y', 1))/friction_t

    # Update phi
    lap_mu = calculate_derivative(mu, 'laplacian', 0)
    Jadv_x = phi*ux
    Jadv_y = phi*uy

    phi -= dt * (calculate_derivative(Jadv_x, 'wrt_x', 0, gammadot*phi)
               + calculate_derivative(Jadv_y, 'wrt_y', 1))
    phi += dt * mobility * lap_mu

    # Update p (no polarization in the pure-droplet limit)
    if c0 > 0.0:
        wall_gradient = gammadot*np.ones_like(ux)
        duxdx = calculate_derivative(ux, 'wrt_x', 0, wall_gradient)
        duxdy = calculate_derivative(ux, 'wrt_y', 0, wall_gradient)
        duydx = calculate_derivative(uy, 'wrt_x', 1)
        duydy = calculate_derivative(uy, 'wrt_y', 1)

        Dxx = duxdx
        Dyy = duydy
        Dxy = 0.5*(duydx + duxdy)
        Dyx = Dxy
        Wxy = 0.5*(duydx - duxdy)
        Wyx = -Wxy

        # Calculate both rates before updating px and py (forward Euler)
        dpxdt = -ux*calculate_derivative(px, 'wrt_x', 0) - uy*calculate_derivative(px, 'wrt_y', 0)
        dpydt = -ux*calculate_derivative(py, 'wrt_x', 1) - uy*calculate_derivative(py, 'wrt_y', 1)
        dpxdt += -Wxy*py + 0.5*shape*(Dxx*px + Dxy*py) - (2.0*px + epsilon*dphidx)/(2.0*friction_r)
        dpydt += -Wyx*px + 0.5*shape*(Dyx*px + Dyy*py) - (2.0*py + epsilon*dphidy)/(2.0*friction_r)

        px += dt * dpxdt
        py += dt * dpydt

D_list = []
time_list = []

# Time evolution
for step in range(steps):
    if step % int(1/dt) == 0:
        print(f"t = {step*dt}; phi0 = {np.mean(phi)}; c0 = {np.mean(c)}")

        D, R_avg = calculate_deformation(phi, dx)
        D_list.append(D)
        time_list.append(step*dt)

        if SAVE:
            np.savetxt(f'./data/phi.txt.{int(step*dt)}', phi)
            np.savetxt(f'./data/ux.txt.{int(step*dt)}', ux)
            np.savetxt(f'./data/uy.txt.{int(step*dt)}', uy)
            np.savetxt(f'./data/c.txt.{int(step*dt)}', c)
            np.savetxt(f'./data/px.txt.{int(step*dt)}', px)
            np.savetxt(f'./data/py.txt.{int(step*dt)}', py)

    update(gammadot)

D, R_avg = calculate_deformation(phi, dx)
Ca = viscosity * gammadot * R_avg / sigma0

np.savetxt('D-Ca.txt', [[Ca, D]])
np.savetxt('D-time.txt', np.column_stack((time_list, D_list)))
