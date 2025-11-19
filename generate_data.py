import numpy as np
import os

def simulate_wave_2d(
    nx=100, ny=100,
    nt=300,        # number of timesteps
    c=1.0,         # wave speed
    dx=1.0, dy=1.0,
    dt=0.5,        # to satisfy CFL
    amp=1.0,       # initial amplitude
    sigma=8.0      # width of Gaussian
):
    """
    Returns: frames (list of 2D arrays)
    Each frame is u(x,y,t)
    """
    
    # Allocate fields
    u_prev = np.zeros((nx, ny))
    u      = np.zeros((nx, ny))
    u_next = np.zeros((nx, ny))
    
    # Grid coordinates
    x = np.arange(nx)
    y = np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition: Gaussian bump
    cx, cy = nx//2, ny//2
    u[:] = amp * np.exp(-((X - cx)**2 + (Y - cy)**2) / sigma**2)

    # For t = -1 (previous timestep), assume zero velocity:
    u_prev[:] = u.copy()

    frames = []
    frames.append(u.copy())


    c_map = np.ones((nx, ny))
    # c_map[30:50, 30:80] = 0.5  # slow region = anomaly

    # Precompute constant
    c2dt2 = (c_map * dt)**2

    for n in range(1, nt):

        if n == 150:
            u[40:60, 40:60] += 0.05   # impulse anomaly
        # Compute Laplacian
        lap = (
            (np.roll(u,  1, axis=0) - 2*u + np.roll(u, -1, axis=0)) / dx**2 +
            (np.roll(u,  1, axis=1) - 2*u + np.roll(u, -1, axis=1)) / dy**2
        )

        # Update using central time difference
        u_next = 2*u - u_prev + c2dt2 * lap

        # Dirichlet boundary: set edges to zero
        u_next[0, :] = 0
        u_next[-1, :] = 0
        u_next[:, 0] = 0
        u_next[:, -1] = 0

        # Rotate time levels
        u_prev, u = u, u_next

        # Save frame
        frames.append(u.copy())

    return frames

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    frames = simulate_wave_2d(nt=400)

    for t, frame in enumerate(frames):
        np.save(f"data/frame_{t:04d}.npy", frame)