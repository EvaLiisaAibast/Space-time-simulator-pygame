import pygame
import numpy as np
import math
import random
import sys
import csv
from datetime import datetime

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
FONT_SIZE = 16

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gravitational Field Visualization")
clock = pygame.time.Clock()
font = pygame.font.Font(None, FONT_SIZE * 2)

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
# ANALYSIS STATE
# -----------------------------
measurement_pos = None
measurement_data = None
selected_bh = 0
selected_star = None
recording_data = []
recording_active = False
show_help = True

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

def potential_field(sx, sy, masses):
    """Calculate gravitational potential at position (sx, sy)"""
    potential = 0.0
    for mx, my, m, vx, vy in masses:
        dx = mx - sx
        dy = my - sy
        dist = math.sqrt(dx*dx + dy*dy) + 1.0
        potential -= G_CONST * m / dist
    return potential

def escape_velocity(sx, sy, masses):
    """Calculate escape velocity at position (sx, sy)"""
    potential = potential_field(sx, sy, masses)
    if potential >= 0:
        return 0.0
    return math.sqrt(-2 * potential)

def calculate_measurement(sx, sy, masses):
    """Calculate full physics measurements at position"""
    ax, ay = grav_accel(sx, sy, masses)
    accel_mag = math.sqrt(ax*ax + ay*ay)
    potential = potential_field(sx, sy, masses)
    esc_vel = escape_velocity(sx, sy, masses)
    return {
        'accel': (ax, ay),
        'accel_mag': accel_mag,
        'potential': potential,
        'escape_velocity': esc_vel
    }

def export_csv(data, filename=None):
    """Export recorded data to CSV file"""
    if not data:
        return None
    if filename is None:
        filename = f"gravity_sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'x', 'y', 'vx', 'vy', 'accel_x', 'accel_y', 'accel_mag', 'potential', 'escape_vel'])
        for row in data:
            writer.writerow(row)
    return filename

def draw_text(surface, text, x, y, color=(255, 255, 255), size=None):
    """Draw text on surface"""
    if size is None:
        rendered = font.render(text, True, color)
    else:
        f = pygame.font.Font(None, size * 2)
        rendered = f.render(text, True, color)
    surface.blit(rendered, (x, y))
    return rendered.get_height() + 2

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
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click - measurement
                measurement_pos = (mouse_x, mouse_y)
                measurement_data = calculate_measurement(mouse_x, mouse_y, masses)
            elif event.button == 3:  # Right click - select nearest star
                min_dist = float('inf')
                nearest_idx = None
                for i in range(NUM_STARS):
                    sx, sy = stars[i,0], stars[i,1]
                    dist = math.hypot(sx - mouse_x, sy - mouse_y)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_idx = i
                if min_dist < 50:
                    selected_star = nearest_idx
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_h:
                show_help = not show_help
            elif event.key == pygame.K_c:
                measurement_pos = None
                measurement_data = None
                selected_star = None
                recording_data = []
                recording_active = False
            elif event.key == pygame.K_r:
                if recording_active:
                    filename = export_csv(recording_data)
                    print(f"Data exported to {filename}")
                    recording_active = False
                    recording_data = []
                else:
                    recording_active = True
                    recording_data = []
            elif event.key == pygame.K_1:
                selected_bh = 0
            elif event.key == pygame.K_2:
                selected_bh = min(1, NUM_BH - 1)
            elif event.key == pygame.K_UP:
                masses[selected_bh, 2] = min(masses[selected_bh, 2] + 0.1, 10.0)
            elif event.key == pygame.K_DOWN:
                masses[selected_bh, 2] = max(masses[selected_bh, 2] - 0.1, 0.5)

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
        # Record data if selected star and recording active
        if recording_active and selected_star == i:
            accel_mag = math.sqrt(ax*ax + ay*ay)
            potential = potential_field(sx, sy, masses)
            esc_vel = escape_velocity(sx, sy, masses)
            recording_data.append([time_val, sx, sy, stars[i,2], stars[i,3], ax, ay, accel_mag, potential, esc_vel])

    # Draw trails with glow
    for i in range(NUM_STARS):
        layer = stars[i,6]
        brightness = 200 / layer
        for j in range(MAX_TRAIL-1):
            x1,y1 = trails[i,j]
            x2,y2 = trails[i,j+1]
            # Only draw if both points are valid (non-zero)
            if x1 != 0 and y1 != 0 and x2 != 0 and y2 != 0:
                pygame.draw.line(screen,(brightness,brightness,255),(int(x1),int(y1)),(int(x2),int(y2)),1)
        pygame.draw.circle(screen,(255,255,255),(int(stars[i,0]),int(stars[i,1])),2+layer)
        # Highlight selected star
        if selected_star == i:
            pygame.draw.circle(screen,(255,100,100),(int(stars[i,0]),int(stars[i,1])),8,2)

    # Draw BHs
    for idx, (mx,my,m,vx,vy) in enumerate(masses):
        pygame.draw.circle(screen,(0,0,0),(int(mx),int(my)),BH_RADIUS)
        draw_photon_ring(screen,int(mx),int(my),m)
        # Highlight selected BH
        if idx == selected_bh:
            pygame.draw.circle(screen,(100,255,100),(int(mx),int(my)),BH_RADIUS+5,2)

    # Draw measurement marker
    if measurement_pos and measurement_data:
        pygame.draw.circle(screen,(255,255,0),measurement_pos,10,2)
        pygame.draw.line(screen,(255,255,0),measurement_pos,
                         (measurement_pos[0]+measurement_data['accel'][0]*500,
                          measurement_pos[1]+measurement_data['accel'][1]*500),2)

    # On-screen display
    y_offset = 10
    if show_help:
        y_offset += draw_text(screen, "CONTROLS:", 10, y_offset, (150, 200, 255))
        y_offset += draw_text(screen, "L-Click: Measure field", 10, y_offset)
        y_offset += draw_text(screen, "R-Click: Select star", 10, y_offset)
        y_offset += draw_text(screen, "1/2: Select BH", 10, y_offset)
        y_offset += draw_text(screen, "UP/DOWN: Adjust mass", 10, y_offset)
        y_offset += draw_text(screen, "R: Toggle recording", 10, y_offset)
        y_offset += draw_text(screen, "C: Clear all", 10, y_offset)
        y_offset += draw_text(screen, "H: Toggle help", 10, y_offset)
        y_offset += 10

    # Show selected BH info
    y_offset += draw_text(screen, f"Selected BH: {selected_bh + 1}", 10, y_offset, (100, 255, 100))
    y_offset += draw_text(screen, f"Mass: {masses[selected_bh, 2]:.2f}", 10, y_offset)
    y_offset += 10

    # Show measurement data
    if measurement_data:
        y_offset += draw_text(screen, "MEASUREMENT:", 10, y_offset, (255, 255, 0))
        y_offset += draw_text(screen, f"Acceleration: {measurement_data['accel_mag']:.4f}", 10, y_offset)
        y_offset += draw_text(screen, f"Potential: {measurement_data['potential']:.2f}", 10, y_offset)
        y_offset += draw_text(screen, f"Escape Vel: {measurement_data['escape_velocity']:.2f}", 10, y_offset)
        y_offset += 10

    # Show recording status
    if recording_active:
        status_color = (255, 100, 100) if selected_star is None else (100, 255, 100)
        msg = "Recording (select star!)" if selected_star is None else f"Recording star {selected_star}"
        y_offset += draw_text(screen, msg, 10, y_offset, status_color)
        y_offset += draw_text(screen, f"Samples: {len(recording_data)}", 10, y_offset, status_color)
    elif recording_data:
        y_offset += draw_text(screen, f"Last export: {len(recording_data)} samples", 10, y_offset, (150, 150, 150))

    pygame.display.flip()

pygame.quit()
sys.exit()

