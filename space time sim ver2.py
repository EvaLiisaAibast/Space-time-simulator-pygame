import pygame
import numpy as np
import math
import random
import sys

# -----------------------------
# CONFIG
# -----------------------------
WIDTH, HEIGHT = 800, 600
NUM_STARS = 600
NUM_BH = 2
TIME_SCALE = 0.3
GRID_SPACING = 50
G_CONST = 10000.0
MAX_TRAIL = 12
BH_RADIUS = 25
ACC_RADIUS = 120
GRAV_WAVE_INTENSITY = 10
DEPTH_LAYERS = 3
MOUSE_INFLUENCE = 0.05

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("1")
clock = pygame.time.Clock()

# Black holes: x, y, mass, vx, vy
masses = np.zeros((NUM_BH,5), dtype=np.float32)
for i in range(NUM_BH):
    masses[i,0] = random.uniform(WIDTH*0.3, WIDTH*0.7)
    masses[i,1] = random.uniform(HEIGHT*0.3, HEIGHT*0.7)
    masses[i,2] = random.uniform(2.5,3.5)
    masses[i,3] = random.uniform(-0.05,0.05)
    masses[i,4] = random.uniform(-0.05,0.05)

# Stars: x, y, vx, vy, life, color_phase, layer
stars = np.zeros((NUM_STARS,7), dtype=np.float32)
for i in range(NUM_STARS):
    stars[i,0] = random.uniform(0, WIDTH)
    stars[i,1] = random.uniform(0, HEIGHT)
    stars[i,2] = random.uniform(-0.25,0.25)
    stars[i,3] = random.uniform(-0.25,0.25)
    stars[i,4] = random.randint(400,800)
    stars[i,5] = random.uniform(0,2*math.pi)
    stars[i,6] = random.randint(1, DEPTH_LAYERS)

trails = np.zeros((NUM_STARS, MAX_TRAIL, 2), dtype=np.float32)

# -----------------------------
# HELPERS
# -----------------------------
def grav_accel(sx, sy, masses):
    ax, ay = 0.0, 0.0
    for mx, my, m, vx, vy in masses:
        dx = mx - sx
        dy = my - sy
        dist2 = dx*dx + dy*dy + 1.0
        dist = math.sqrt(dist2)
        force = G_CONST*m / (dist2*(1+dist/ACC_RADIUS)**2)
        ax += force*dx/dist
        ay += force*dy/dist
    return ax, ay

def warp_grid(x, y, masses, time_val):
    wx, wy = x, y
    for mx, my, m, vx, vy in masses:
        dx = wx - mx
        dy = wy - my
        dist = math.sqrt(dx*dx + dy*dy)+1.0
        warp_factor = m*300 / (dist*dist)
        wx += math.sin(time_val+dist/50)*GRAV_WAVE_INTENSITY + dx*warp_factor*0.001
        wy += math.cos(time_val+dist/50)*GRAV_WAVE_INTENSITY + dy*warp_factor*0.001
    return wx, wy

def draw_photon_ring(surface, mx, my, mass):
    for r in range(int(BH_RADIUS*2), int(BH_RADIUS*3)):
        alpha = max(0, 255 - (r-int(BH_RADIUS*2))*85)
        color = (255,200,50,alpha)
        s = pygame.Surface((r*2,r*2), pygame.SRCALPHA)
        pygame.draw.circle(s, color, (r,r), r, width=2)
        surface.blit(s, (int(mx)-r,int(my)-r), special_flags=pygame.BLEND_ADD)

# -----------------------------
# MAIN LOOP
# -----------------------------
running = True
time_val = 0

while running:
    dt = clock.tick(60)
    time_val += dt*0.001*TIME_SCALE
    mouse_x, mouse_y = pygame.mouse.get_pos()
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill((5,5,10))

    # Grid
    for gx in range(0, WIDTH, GRID_SPACING):
        x1,y1 = warp_grid(gx,0,masses,time_val)
        x2,y2 = warp_grid(gx,HEIGHT,masses,time_val)
        pygame.draw.line(screen,(15,15,40),(x1,y1),(x2,y2))
    for gy in range(0, HEIGHT, GRID_SPACING):
        x1,y1 = warp_grid(0,gy,masses,time_val)
        x2,y2 = warp_grid(WIDTH,gy,masses,time_val)
        pygame.draw.line(screen,(15,15,40),(x1,y1),(x2,y2))

    # Update stars
    for i in range(NUM_STARS):
        sx,sy = stars[i,0], stars[i,1]
        ax,ay = grav_accel(sx,sy,masses)
        # Gravity
        stars[i,2] += ax*dt*0.001
        stars[i,3] += ay*dt*0.001
        # Mouse influence
        dx, dy = mouse_x - sx, mouse_y - sy
        dist = math.hypot(dx, dy) + 1
        stars[i,2] += dx * MOUSE_INFLUENCE / dist
        stars[i,3] += dy * MOUSE_INFLUENCE / dist
        # Update positions
        stars[i,0] += stars[i,2]*dt
        stars[i,1] += stars[i,3]*dt
        # Age & respawn
        stars[i,4] -= 1
        if stars[i,4] <= 0:
            stars[i,0] = random.uniform(0, WIDTH)
            stars[i,1] = random.uniform(0, HEIGHT)
            stars[i,2] = random.uniform(-0.25,0.25)
            stars[i,3] = random.uniform(-0.25,0.25)
            stars[i,4] = random.randint(400,800)
            stars[i,5] = random.uniform(0,2*math.pi)
            stars[i,6] = random.randint(1, DEPTH_LAYERS)
        # Trails
        trails[i,1:] = trails[i,:-1]
        trails[i,0,0] = stars[i,0]
        trails[i,0,1] = stars[i,1]

    # Draw trails with glow
    for i in range(NUM_STARS):
        layer = stars[i,6]
        brightness = 200 / layer
        for j in range(MAX_TRAIL-1):
            x1,y1 = trails[i,j]
            x2,y2 = trails[i,j+1]
            pygame.draw.line(screen,(brightness,brightness,255),(x1,y1),(x2,y2),1)
        pygame.draw.circle(screen,(255,255,255),(int(stars[i,0]),int(stars[i,1])),2+layer)

    # Draw BHs
    for mx,my,m,vx,vy in masses:
        pygame.draw.circle(screen,(0,0,0),(int(mx),int(my)),BH_RADIUS)
        draw_photon_ring(screen,int(mx),int(my),m)

    pygame.display.flip()

pygame.quit()
sys.exit()

