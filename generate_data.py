import numpy as np
import os

def simulate_wave_2d(
    nx=100, ny=100,
    nt=300, # number of timesteps
    c_map=None, # wave speed distribution
    dx=1.0, dy=1.0,
    dt=0.5, # to satisfy CFL
    amp=1.0, # initial amplitude
    sigma=8.0, # width of Gaussian
    temporal_anomaly=False
):
    """
    Returns: frames (list of 2D arrays)
    each frame is u(x,y,t)
    """
    
    # allocate fields
    u_prev = np.zeros((nx, ny))
    u      = np.zeros((nx, ny))
    u_next = np.zeros((nx, ny))
    
    # grid coordinates
    x = np.arange(nx)
    y = np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # initial condition: gaussian bump
    cx, cy = nx//2, ny//2
    u[:] = amp * np.exp(-((X - cx)**2 + (Y - cy)**2) / sigma**2)

    # assume zero velocity for prev timestep
    u_prev[:] = u.copy()

    frames = []
    frames.append(u.copy())

    # define uniform wave speed distribution for ground truth
    if c_map == None:
        c_map = np.ones((nx,ny))
    else:
        if c_map.shape != (nx, ny):
            raise ValueError('c_map shape must match nx and ny')

    # Precompute constant
    c2dt2 = (c_map * dt)**2

    for n in range(1, nt):
        if temporal_anomaly:
            if n == 150:
                u[40:60, 40:60] += 0.05   # impulse anomaly
        # Compute Laplacian
        lap = (
            (np.roll(u,  1, axis=0) - 2*u + np.roll(u, -1, axis=0)) / dx**2 +
            (np.roll(u,  1, axis=1) - 2*u + np.roll(u, -1, axis=1)) / dy**2
        )

        #  using central time difference
        u_next = 2*u - u_prev + c2dt2 * lap

        # Reflecting boundary: set edges to zero
        u_next[0, :]   = u_next[1, :]
        u_next[-1, :]  = u_next[-2, :]
        u_next[:, 0]   = u_next[:, 1]
        u_next[:, -1]  = u_next[:, -2]

        # Rotate time levels
        u_prev, u = u, u_next

        # Save frame
        frames.append(u.copy())

    return frames

def c_map_GT(nx, ny):
    return np.ones((nx, ny))

def c_map_spatial_anomaly(nx, ny):
    pass

if __name__ == '__main__':
    os.makedirs('data/reflecting/ground_truth', exist_ok=True)
    os.makedirs('data/reflecting/temporal_anomaly', exist_ok=True)

    nt = 400
    # ground_truth
    frames_gt = simulate_wave_2d(nt=nt, temporal_anomaly=False)
    frames_ta = simulate_wave_2d(nt=nt, temporal_anomaly=True)



    for t in range(nt):
        np.save(f"data/reflecting/ground_truth/frame_{t:04d}.npy", frames_gt[t])
        np.save(f"data/reflecting/temporal_anomaly/frame_{t:04d}.npy", frames_ta[t])