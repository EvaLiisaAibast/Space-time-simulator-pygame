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
SOFTENING = 10.0  # Proper softening for N-body simulations

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gravitational Field Visualization")
clock = pygame.time.Clock()
font = pygame.font.Font(None, FONT_SIZE * 2)

# -----------------------------
# PHYSICS ENGINE (Core - no pygame dependencies)
# -----------------------------
def grav_accel(sx, sy, masses, stars=None, include_star_gravity=False):
    """Calculate gravitational acceleration using proper softening
    
    Args:
        sx, sy: Position of the body
        masses: Array of black holes [x, y, mass, vx, vy]
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass] (optional)
        include_star_gravity: If True, include star-star gravity (O(N^2))
    
    Returns:
        ax, ay: Acceleration components
    """
    ax, ay = 0.0, 0.0
    
    # Black hole gravity
    for mx, my, m, vx, vy in masses:
        dx = mx - sx
        dy = my - sy
        dist2 = dx*dx + dy*dy + SOFTENING**2
        dist = math.sqrt(dist2)
        force = G_CONST * m / dist2
        ax += force * dx / dist
        ay += force * dy / dist
    
    # Star-star gravity (true N-body)
    if include_star_gravity and stars is not None:
        for i in range(len(stars)):
            dx = stars[i,0] - sx
            dy = stars[i,1] - sy
            dist2 = dx*dx + dy*dy + SOFTENING**2
            dist = math.sqrt(dist2)
            # Use star mass from column 7
            force = G_CONST * stars[i,7] / dist2
            ax += force * dx / dist
            ay += force * dy / dist
    
    return ax, ay

def compute_kinetic_energy(stars):
    """Compute total kinetic energy of all stars (using star masses)"""
    ke = 0.0
    for i in range(len(stars)):
        vx, vy = stars[i,2], stars[i,3]
        mass = stars[i,7]  # Star mass from column 7
        ke += 0.5 * mass * (vx*vx + vy*vy)
    return ke

def compute_potential_energy(stars, masses, include_star_gravity=False):
    """Compute total gravitational potential energy
    
    Args:
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        masses: Array of black holes [x, y, mass, vx, vy]
        include_star_gravity: If True, include star-star potential
    """
    pe = 0.0
    
    # Star-mass potential
    for i in range(len(stars)):
        sx, sy = stars[i,0], stars[i,1]
        smass = stars[i,7]
        for mx, my, m, vx, vy in masses:
            dx = mx - sx
            dy = my - sy
            dist = math.sqrt(dx*dx + dy*dy + SOFTENING**2)
            pe -= G_CONST * smass * m / dist
    
    # Star-star potential (true N-body)
    if include_star_gravity:
        for i in range(len(stars)):
            for j in range(i+1, len(stars)):
                dx = stars[j,0] - stars[i,0]
                dy = stars[j,1] - stars[i,1]
                dist = math.sqrt(dx*dx + dy*dy + SOFTENING**2)
                pe -= G_CONST * stars[i,7] * stars[j,7] / dist
    
    return pe

def compute_total_energy(stars, masses, include_star_gravity=False):
    """Compute total energy (kinetic + potential)"""
    return compute_kinetic_energy(stars) + compute_potential_energy(stars, masses, include_star_gravity)

def compute_momentum(stars, masses):
    """Compute total linear momentum (stars + black holes)"""
    px, py = 0.0, 0.0
    
    # Star momentum
    for i in range(len(stars)):
        vx, vy = stars[i,2], stars[i,3]
        mass = stars[i,7]
        px += mass * vx
        py += mass * vy
    
    # Black hole momentum
    for mx, my, m, vx, vy in masses:
        px += m * vx
        py += m * vy
    
    return px, py

def compute_angular_momentum(stars, masses):
    """Compute total angular momentum about center (stars + black holes)"""
    L = 0.0
    cx, cy = WIDTH/2, HEIGHT/2  # Center of simulation
    
    # Star angular momentum
    for i in range(len(stars)):
        sx, sy = stars[i,0], stars[i,1]
        vx, vy = stars[i,2], stars[i,3]
        mass = stars[i,7]
        rx, ry = sx - cx, sy - cy
        L += mass * (rx * vy - ry * vx)
    
    # Black hole angular momentum
    for mx, my, m, vx, vy in masses:
        rx, ry = mx - cx, my - cy
        L += m * (rx * vy - ry * vx)
    
    return L

def compute_max_acceleration(stars, masses, include_star_gravity=False):
    """Compute maximum acceleration magnitude in the system
    
    Used for adaptive timestep calculation.
    
    Args:
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        masses: Array of black holes [x, y, mass, vx, vy]
        include_star_gravity: If True, include star-star gravity
    
    Returns:
        Maximum acceleration magnitude
    """
    max_accel = 0.0
    
    # Check star accelerations
    for i in range(len(stars)):
        ax, ay = stars[i,4], stars[i,5]
        accel_mag = math.sqrt(ax*ax + ay*ay)
        max_accel = max(max_accel, accel_mag)
    
    # Check black hole accelerations (need to compute them)
    for i in range(len(masses)):
        ax, ay = 0.0, 0.0
        
        # Black hole - black hole gravity
        for j in range(len(masses)):
            if i != j:
                dx = masses[j,0] - masses[i,0]
                dy = masses[j,1] - masses[i,1]
                dist2 = dx*dx + dy*dy + SOFTENING**2
                dist = math.sqrt(dist2)
                force = G_CONST * masses[j,2] / dist2
                ax += force * dx / dist
                ay += force * dy / dist
        
        # Black hole - star gravity
        for j in range(len(stars)):
            dx = stars[j,0] - masses[i,0]
            dy = stars[j,1] - masses[i,1]
            dist2 = dx*dx + dy*dy + SOFTENING**2
            dist = math.sqrt(dist2)
            force = G_CONST * stars[j,7] / dist2
            ax += force * dx / dist
            ay += force * dy / dist
        
        accel_mag = math.sqrt(ax*ax + ay*ay)
        max_accel = max(max_accel, accel_mag)
    
    return max_accel

def compute_adaptive_timestep(stars, masses, base_dt, target_accel, min_dt, max_dt, include_star_gravity=False):
    """Compute adaptive timestep based on maximum acceleration
    
    Smaller timestep for large accelerations (close encounters)
    Larger timestep for small accelerations (distant orbits)
    
    Args:
        stars: Array of stars
        masses: Array of black holes
        base_dt: Base timestep
        target_accel: Target acceleration for scaling
        min_dt: Minimum allowed timestep
        max_dt: Maximum allowed timestep
        include_star_gravity: If True, include star-star gravity
    
    Returns:
        Adaptive timestep and number of substeps needed
    """
    max_accel = compute_max_acceleration(stars, masses, include_star_gravity)
    
    if max_accel == 0:
        return max_dt, 1
    
    # Scale timestep inversely with acceleration
    # Higher acceleration → smaller timestep
    scaled_dt = base_dt * target_accel / max_accel
    
    # Clamp to min/max bounds
    dt_adaptive = max(min_dt, min(max_dt, scaled_dt))
    
    # Calculate number of substeps needed
    # We want to maintain the same total integration time
    num_substeps = max(1, int(round(base_dt / dt_adaptive)))
    dt_substep = base_dt / num_substeps
    
    return dt_substep, num_substeps

def generate_solar_system(center_x, center_y, num_planets):
    """Generate a stable solar system with central mass and orbiting planets"""
    bodies = []
    # Central star
    central_mass = 50.0
    bodies.append([center_x, center_y, central_mass, 0, 0])
    
    for i in range(num_planets):
        # Random orbital radius
        radius = 50 + i * 40 + random.uniform(-10, 10)
        angle = random.uniform(0, 2 * math.pi)
        
        # Position
        px = center_x + radius * math.cos(angle)
        py = center_y + radius * math.sin(angle)
        
        # Orbital velocity for circular orbit: v = sqrt(GM/r)
        v_orbital = math.sqrt(G_CONST * central_mass / radius)
        
        # Velocity perpendicular to radius
        vx = -v_orbital * math.sin(angle)
        vy = v_orbital * math.cos(angle)
        
        # Planet mass (much smaller than central)
        pmass = random.uniform(0.1, 0.5)
        
        bodies.append([px, py, pmass, vx, vy])
    
    return np.array(bodies, dtype=np.float32)

# -----------------------------
# MODE STATE (must be defined before initialization)
# -----------------------------
integrator_mode = 'verlet'  # 'verlet' or 'rk4'
barnes_hut_mode = False  # Enable Barnes-Hut for large N
barnes_hut_theta = 0.5  # Opening angle parameter
star_gravity_mode = False  # Enable star-star gravity (true N-body, O(N^2))
adaptive_timestep_mode = False  # Enable adaptive timesteps for close encounters
adaptive_timestep_min = 0.0001  # Minimum timestep
adaptive_timestep_max = 0.01  # Maximum timestep
adaptive_timestep_target_accel = 1.0  # Target acceleration for timestep scaling
collision_mode = False  # Enable collision detection and merging
collision_distance = 5.0  # Distance threshold for collision

# -----------------------------
# INITIALIZATION
# -----------------------------

# Black holes: x, y, mass, vx, vy
masses = np.zeros((NUM_BH,5), dtype=np.float32)
for i in range(NUM_BH):
    masses[i,0] = random.uniform(WIDTH*0.3, WIDTH*0.7)
    masses[i,1] = random.uniform(HEIGHT*0.3, HEIGHT*0.7)
    masses[i,2] = random.uniform(2.5,3.5)
    masses[i,3] = random.uniform(-0.05,0.05)
    masses[i,4] = random.uniform(-0.05,0.05)

# Stars: x, y, vx, vy, ax, ay, layer, mass
stars = np.zeros((NUM_STARS,8), dtype=np.float32)
for i in range(NUM_STARS):
    stars[i,0] = random.uniform(0, WIDTH)
    stars[i,1] = random.uniform(0, HEIGHT)
    stars[i,2] = random.uniform(-0.25,0.25)
    stars[i,3] = random.uniform(-0.25,0.25)
    stars[i,4] = 0.0  # ax
    stars[i,5] = 0.0  # ay
    stars[i,6] = random.randint(1, DEPTH_LAYERS)
    stars[i,7] = random.uniform(0.1, 1.0)  # Star mass

# Initialize accelerations
for i in range(NUM_STARS):
    ax, ay = grav_accel(stars[i,0], stars[i,1], masses, stars, star_gravity_mode)
    stars[i,4] = ax
    stars[i,5] = ay

# Initialize conservation values
initial_energy = compute_total_energy(stars, masses, star_gravity_mode)
initial_momentum = compute_momentum(stars, masses)
initial_angular_momentum = compute_angular_momentum(stars, masses)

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
solar_system_mode = False
original_stars = None
original_masses = None

def step_simulation(stars, masses, dt, integrator='verlet', use_barnes_hut=False, theta=0.5, include_star_gravity=False):
    """Perform one integration step with specified integrator
    
    Args:
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        masses: Array of black holes [x, y, mass, vx, vy]
        dt: Time step
        integrator: 'verlet' or 'rk4'
        use_barnes_hut: Use Barnes-Hut algorithm
        theta: Barnes-Hut opening angle
        include_star_gravity: If True, include star-star gravity (O(N^2))
    """
    # Choose acceleration function
    if use_barnes_hut and len(stars) > 100:
        accel_func = lambda x, y: grav_accel_barnes_hut(x, y, masses, stars, theta)
    else:
        accel_func = lambda x, y: grav_accel(x, y, masses, stars, include_star_gravity)
    
    if integrator == 'verlet':
        # Velocity Verlet (symplectic, good for long-term stability)
        
        # Update stars
        for i in range(len(stars)):
            x, y = stars[i,0], stars[i,1]
            vx, vy = stars[i,2], stars[i,3]
            ax_old, ay_old = stars[i,4], stars[i,5]
            
            stars[i,0] = x + vx * dt + 0.5 * ax_old * dt * dt
            stars[i,1] = y + vy * dt + 0.5 * ay_old * dt * dt
            
            ax_new, ay_new = accel_func(stars[i,0], stars[i,1])
            
            stars[i,2] = vx + 0.5 * (ax_old + ax_new) * dt
            stars[i,3] = vy + 0.5 * (ay_old + ay_new) * dt
            
            stars[i,4] = ax_new
            stars[i,5] = ay_new
        
        # Update black holes (they should move too!)
        for i in range(len(masses)):
            x, y = masses[i,0], masses[i,1]
            vx, vy = masses[i,3], masses[i,4]
            
            # Calculate acceleration from other black holes and stars
            ax, ay = 0.0, 0.0
            
            # Black hole - black hole gravity
            for j in range(len(masses)):
                if i != j:
                    dx = masses[j,0] - x
                    dy = masses[j,1] - y
                    dist2 = dx*dx + dy*dy + SOFTENING**2
                    dist = math.sqrt(dist2)
                    force = G_CONST * masses[j,2] / dist2
                    ax += force * dx / dist
                    ay += force * dy / dist
            
            # Black hole - star gravity
            for j in range(len(stars)):
                dx = stars[j,0] - x
                dy = stars[j,1] - y
                dist2 = dx*dx + dy*dy + SOFTENING**2
                dist = math.sqrt(dist2)
                force = G_CONST * stars[j,7] / dist2
                ax += force * dx / dist
                ay += force * dy / dist
            
            # Update position and velocity (Euler for black holes for simplicity)
            masses[i,3] += ax * dt
            masses[i,4] += ay * dt
            masses[i,0] += masses[i,3] * dt
            masses[i,1] += masses[i,4] * dt
    elif integrator == 'rk4':
        # 4th-order Runge-Kutta (more accurate, not symplectic)
        for i in range(len(stars)):
            x, y = stars[i,0], stars[i,1]
            vx, vy = stars[i,2], stars[i,3]
            
            # k1
            ax1, ay1 = accel_func(x, y)
            vx1, vy1 = vx, vy
            
            # k2
            x2 = x + vx1 * dt * 0.5
            y2 = y + vy1 * dt * 0.5
            ax2, ay2 = accel_func(x2, y2)
            vx2 = vx + ax1 * dt * 0.5
            vy2 = vy + ay1 * dt * 0.5
            
            # k3
            x3 = x + vx2 * dt * 0.5
            y3 = y + vy2 * dt * 0.5
            ax3, ay3 = accel_func(x3, y3)
            vx3 = vx + ax2 * dt * 0.5
            vy3 = vy + ay2 * dt * 0.5
            
            # k4
            x4 = x + vx3 * dt
            y4 = y + vy3 * dt
            ax4, ay4 = accel_func(x4, y4)
            vx4 = vx + ax3 * dt
            vy4 = vy + ay3 * dt
            
            # Update
            stars[i,0] = x + (vx1 + 2*vx2 + 2*vx3 + vx4) * dt / 6
            stars[i,1] = y + (vy1 + 2*vy2 + 2*vy3 + vy4) * dt / 6
            stars[i,2] = vx + (ax1 + 2*ax2 + 2*ax3 + ax4) * dt / 6
            stars[i,3] = vy + (ay1 + 2*ay2 + 2*ay3 + ay4) * dt / 6
            stars[i,4] = accel_func(stars[i,0], stars[i,1])[0]
            stars[i,5] = accel_func(stars[i,0], stars[i,1])[1]

class QuadTreeNode:
    """Quadtree node for Barnes-Hut algorithm"""
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.mass = 0.0
        self.center_of_mass = [0.0, 0.0]
        self.children = None  # None if leaf, list of 4 if internal
        self.body_index = None  # Index of body if leaf
    
    def is_leaf(self):
        return self.children is None
    
    def insert(self, body_idx, bodies, masses):
        """Insert a body into the quadtree"""
        bx, by = bodies[body_idx, 0], bodies[body_idx, 1]
        if not self.contains(bx, by):
            return False
        
        if self.is_leaf():
            if self.body_index is None:
                # Empty leaf, just add the body
                self.body_index = body_idx
                self.mass = masses[body_idx, 2]
                self.center_of_mass = [bx, by]
                return True
            else:
                # Leaf with a body, need to subdivide
                self.subdivide()
                # Re-insert the existing body
                old_idx = self.body_index
                self.body_index = None
                self.insert(old_idx, bodies, masses)
                # Insert the new body
                return self.insert(body_idx, bodies, masses)
        else:
            # Internal node, insert into appropriate child
            for child in self.children:
                if child.insert(body_idx, bodies, masses):
                    self.update_center_of_mass()
                    return True
        return False
    
    def insert_star(self, star_idx, stars):
        """Insert a star into the quadtree (stars array with mass at column 7)"""
        sx, sy = stars[star_idx, 0], stars[star_idx, 1]
        if not self.contains(sx, sy):
            return False
        
        if self.is_leaf():
            if self.body_index is None:
                # Empty leaf, just add the star
                self.body_index = star_idx
                self.mass = stars[star_idx, 7]  # Mass from column 7
                self.center_of_mass = [sx, sy]
                return True
            else:
                # Leaf with a star, need to subdivide
                self.subdivide()
                # Re-insert the existing star
                old_idx = self.body_index
                self.body_index = None
                self.insert_star(old_idx, stars)
                # Insert the new star
                return self.insert_star(star_idx, stars)
        else:
            # Internal node, insert into appropriate child
            for child in self.children:
                if child.insert_star(star_idx, stars):
                    self.update_center_of_mass()
                    return True
        return False
    
    def contains(self, x, y):
        return (self.x <= x < self.x + self.width and 
                self.y <= y < self.y + self.height)
    
    def subdivide(self):
        """Subdivide this node into 4 children"""
        hw = self.width / 2
        hh = self.height / 2
        self.children = [
            QuadTreeNode(self.x, self.y, hw, hh),
            QuadTreeNode(self.x + hw, self.y, hw, hh),
            QuadTreeNode(self.x, self.y + hh, hw, hh),
            QuadTreeNode(self.x + hw, self.y + hh, hw, hh)
        ]
    
    def update_center_of_mass(self):
        """Update center of mass from children"""
        if self.is_leaf():
            return
        
        total_mass = 0.0
        cm_x, cm_y = 0.0, 0.0
        
        for child in self.children:
            if child.mass > 0:
                total_mass += child.mass
                cm_x += child.mass * child.center_of_mass[0]
                cm_y += child.mass * child.center_of_mass[1]
        
        if total_mass > 0:
            self.mass = total_mass
            self.center_of_mass = [cm_x / total_mass, cm_y / total_mass]

def build_quadtree(bodies, masses):
    """Build quadtree from bodies"""
    # Find bounds
    min_x = np.min(bodies[:, 0])
    max_x = np.max(bodies[:, 0])
    min_y = np.min(bodies[:, 1])
    max_y = np.max(bodies[:, 1])
    
    # Add padding
    width = max(max_x - min_x, 1.0) * 1.1
    height = max(max_y - min_y, 1.0) * 1.1
    
    root = QuadTreeNode(min_x, min_y, width, height)
    
    # Insert all bodies
    for i in range(len(bodies)):
        root.insert(i, bodies, masses)
    
    return root

def barnes_hut_accel(x, y, node, theta):
    """Calculate acceleration using Barnes-Hut approximation"""
    if node.mass == 0:
        return 0.0, 0.0
    
    dx = node.center_of_mass[0] - x
    dy = node.center_of_mass[1] - y
    dist = math.sqrt(dx*dx + dy*dy + SOFTENING**2)
    
    if node.is_leaf():
        # Leaf node, use exact calculation
        force = G_CONST * node.mass / (dist*dist)
        return force * dx / dist, force * dy / dist
    
    # Check if node is far enough to use approximation
    if node.width / dist < theta:
        # Use center of mass approximation
        force = G_CONST * node.mass / (dist*dist)
        return force * dx / dist, force * dy / dist
    
    # Node is too close, recurse to children
    ax, ay = 0.0, 0.0
    for child in node.children:
        cax, cay = barnes_hut_accel(x, y, child, theta)
        ax += cax
        ay += cay
    
    return ax, ay

def grav_accel_barnes_hut(sx, sy, masses, stars, theta):
    """Calculate acceleration using Barnes-Hut for star-star interactions"""
    ax, ay = 0.0, 0.0
    
    # Exact calculation for masses (black holes)
    for mx, my, m, vx, vy in masses:
        dx = mx - sx
        dy = my - sy
        dist2 = dx*dx + dy*dy + SOFTENING**2
        dist = math.sqrt(dist2)
        force = G_CONST * m / dist2
        ax += force * dx / dist
        ay += force * dy / dist
    
    # Barnes-Hut for star-star interactions
    if len(stars) > 100:  # Only use Barnes-Hut for large N
        # Build quadtree directly from stars
        tree = build_quadtree_from_stars(stars)
        # Calculate acceleration from tree
        tax, tay = barnes_hut_accel(sx, sy, tree, theta)
        ax += tax
        ay += tay
    else:
        # Direct calculation for small N
        for i in range(len(stars)):
            dx = stars[i,0] - sx
            dy = stars[i,1] - sy
            dist2 = dx*dx + dy*dy + SOFTENING**2
            dist = math.sqrt(dist2)
            # Use actual star mass from column 7
            force = G_CONST * stars[i,7] / dist2
            ax += force * dx / dist
            ay += force * dy / dist
    
    return ax, ay

def build_quadtree_from_stars(stars):
    """Build quadtree from stars array [x, y, vx, vy, ax, ay, layer, mass]"""
    # Find bounds
    min_x = np.min(stars[:, 0])
    max_x = np.max(stars[:, 0])
    min_y = np.min(stars[:, 1])
    max_y = np.max(stars[:, 1])
    
    # Add padding
    width = max(max_x - min_x, 1.0) * 1.1
    height = max(max_y - min_y, 1.0) * 1.1
    
    root = QuadTreeNode(min_x, min_y, width, height)
    
    # Insert all stars
    for i in range(len(stars)):
        root.insert_star(i, stars)
    
    return root

def detect_and_merge_collisions(stars, masses, collision_dist):
    """Detect and merge collisions between stars and black holes
    
    Args:
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        masses: Array of black holes [x, y, mass, vx, vy]
        collision_dist: Distance threshold for collision
    
    Returns:
        stars, masses: Updated arrays after merging
    """
    # Check star-black hole collisions
    stars_to_remove = []
    for i in range(len(stars)):
        sx, sy = stars[i,0], stars[i,1]
        smass = stars[i,7]
        
        for j in range(len(masses)):
            mx, my = masses[j,0], masses[j,1]
            mmass = masses[j,2]
            
            dx = sx - mx
            dy = sy - my
            dist = math.sqrt(dx*dx + dy*dy)
            
            if dist < collision_dist:
                # Collision detected - merge into black hole
                # Conserve momentum: (m1*v1 + m2*v2) / (m1 + m2)
                total_mass = smass + mmass
                new_vx = (smass * stars[i,2] + mmass * masses[j,3]) / total_mass
                new_vy = (smass * stars[i,3] + mmass * masses[j,4]) / total_mass
                
                # Update black hole
                masses[j,2] = total_mass
                masses[j,3] = new_vx
                masses[j,4] = new_vy
                
                # Mark star for removal
                stars_to_remove.append(i)
                break  # Star can only merge with one black hole
    
    # Remove merged stars (in reverse order to preserve indices)
    for i in sorted(stars_to_remove, reverse=True):
        stars = np.delete(stars, i, axis=0)
    
    return stars, masses

# -----------------------------
# VISUALIZATION HELPERS
# -----------------------------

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

def potential_field(sx, sy, masses, stars=None, include_star_gravity=False):
    """Calculate gravitational potential at position (sx, sy)
    
    Args:
        sx, sy: Position
        masses: Array of black holes [x, y, mass, vx, vy]
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        include_star_gravity: If True, include star contributions
    """
    potential = 0.0
    
    # Black hole potential
    for mx, my, m, vx, vy in masses:
        dx = mx - sx
        dy = my - sy
        dist = math.sqrt(dx*dx + dy*dy) + 1.0
        potential -= G_CONST * m / dist
    
    # Star potential
    if include_star_gravity and stars is not None:
        for i in range(len(stars)):
            dx = stars[i,0] - sx
            dy = stars[i,1] - sy
            dist = math.sqrt(dx*dx + dy*dy) + 1.0
            potential -= G_CONST * stars[i,7] / dist
    
    return potential

def escape_velocity(sx, sy, masses, stars=None, include_star_gravity=False):
    """Calculate escape velocity at position (sx, sy)
    
    Args:
        sx, sy: Position
        masses: Array of black holes [x, y, mass, vx, vy]
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        include_star_gravity: If True, include star contributions
    """
    potential = potential_field(sx, sy, masses, stars, include_star_gravity)
    if potential >= 0:
        return 0.0
    return math.sqrt(-2 * potential)

def calculate_measurement(sx, sy, masses, stars=None, include_star_gravity=False):
    """Calculate full physics measurements at position
    
    Args:
        sx, sy: Position
        masses: Array of black holes [x, y, mass, vx, vy]
        stars: Array of stars [x, y, vx, vy, ax, ay, layer, mass]
        include_star_gravity: If True, include star contributions
    """
    ax, ay = grav_accel(sx, sy, masses, stars, include_star_gravity)
    accel_mag = math.sqrt(ax*ax + ay*ay)
    potential = potential_field(sx, sy, masses, stars, include_star_gravity)
    esc_vel = escape_velocity(sx, sy, masses, stars, include_star_gravity)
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
                measurement_data = calculate_measurement(mouse_x, mouse_y, masses, stars, star_gravity_mode)
            elif event.button == 3:  # Right click - select nearest star
                min_dist = float('inf')
                nearest_idx = None
                for i in range(len(stars)):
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
            elif event.key == pygame.K_x:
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
                selected_bh = min(1, len(masses) - 1)
            elif event.key == pygame.K_UP:
                masses[selected_bh, 2] = min(masses[selected_bh, 2] + 0.1, 10.0)
            elif event.key == pygame.K_DOWN:
                masses[selected_bh, 2] = max(masses[selected_bh, 2] - 0.1, 0.5)
            elif event.key == pygame.K_s:
                # Toggle solar system mode
                if not solar_system_mode:
                    # Save original state
                    original_stars = stars.copy()
                    original_masses = masses.copy()
                    # Generate solar system
                    solar_bodies = generate_solar_system(WIDTH/2, HEIGHT/2, 8)
                    # Update masses with solar system
                    masses = solar_bodies[:1]  # Central star
                    # Convert remaining bodies to star format
                    num_planets = len(solar_bodies) - 1
                    stars = np.zeros((num_planets, 8), dtype=np.float32)
                    for i in range(num_planets):
                        stars[i,0] = solar_bodies[i+1,0]
                        stars[i,1] = solar_bodies[i+1,1]
                        stars[i,2] = solar_bodies[i+1,3]
                        stars[i,3] = solar_bodies[i+1,4]
                        stars[i,4] = 0.0
                        stars[i,5] = 0.0
                        stars[i,6] = 1
                        stars[i,7] = solar_bodies[i+1,2]  # Planet mass
                    # Initialize accelerations
                    for i in range(num_planets):
                        ax, ay = grav_accel(stars[i,0], stars[i,1], masses, stars, star_gravity_mode)
                        stars[i,4] = ax
                        stars[i,5] = ay
                    # Reset conservation values
                    initial_energy = compute_total_energy(stars, masses, star_gravity_mode)
                    initial_momentum = compute_momentum(stars, masses)
                    initial_angular_momentum = compute_angular_momentum(stars, masses)
                    # Reset trails
                    trails = np.zeros((num_planets, MAX_TRAIL, 2), dtype=np.float32)
                    solar_system_mode = True
                else:
                    # Restore original state
                    if original_stars is not None and original_masses is not None:
                        stars[:] = original_stars
                        masses[:] = original_masses
                        # Reset conservation values
                        initial_energy = compute_total_energy(stars, masses, star_gravity_mode)
                        initial_momentum = compute_momentum(stars, masses)
                        initial_angular_momentum = compute_angular_momentum(stars, masses)
                        trails = np.zeros((len(original_stars), MAX_TRAIL, 2), dtype=np.float32)
                    solar_system_mode = False
            elif event.key == pygame.K_i:
                # Toggle integrator mode
                integrator_mode = 'rk4' if integrator_mode == 'verlet' else 'verlet'
            elif event.key == pygame.K_b:
                # Toggle Barnes-Hut mode
                barnes_hut_mode = not barnes_hut_mode
            elif event.key == pygame.K_g:
                # Toggle star-gravity mode (true N-body)
                star_gravity_mode = not star_gravity_mode
            elif event.key == pygame.K_t:
                # Toggle adaptive timestep mode
                adaptive_timestep_mode = not adaptive_timestep_mode
            elif event.key == pygame.K_c:
                # Toggle collision mode
                collision_mode = not collision_mode
            elif event.key == pygame.K_x:
                # Clear all measurements and selections
                measurement_pos = None
                measurement_data = None
                selected_star = None
                recording_active = False
                recording_data = []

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

    # Update stars using separated physics engine
    dt_physics = dt * 0.001
    if adaptive_timestep_mode:
        # Use adaptive timestep with substeps based on maximum acceleration
        dt_substep, num_substeps = compute_adaptive_timestep(stars, masses, dt_physics, 
                                                             adaptive_timestep_target_accel,
                                                             adaptive_timestep_min, adaptive_timestep_max,
                                                             star_gravity_mode)
        # Take multiple substeps for accuracy
        for _ in range(num_substeps):
            step_simulation(stars, masses, dt_substep, integrator_mode, barnes_hut_mode, barnes_hut_theta, star_gravity_mode)
    else:
        step_simulation(stars, masses, dt_physics, integrator_mode, barnes_hut_mode, barnes_hut_theta, star_gravity_mode)
    
    # Collision detection and merging
    if collision_mode:
        stars, masses = detect_and_merge_collisions(stars, masses, collision_distance)
        # Resize trails array if stars were removed
        if len(stars) < len(trails):
            trails = np.zeros((len(stars), MAX_TRAIL, 2), dtype=np.float32)
    
    # Update trails and recording
    for i in range(len(stars)):
        trails[i,1:] = trails[i,:-1]
        trails[i,0,0] = stars[i,0]
        trails[i,0,1] = stars[i,1]
        
        # Record data if selected star and recording active
        if recording_active and selected_star == i:
            ax, ay = stars[i,4], stars[i,5]
            accel_mag = math.sqrt(ax*ax + ay*ay)
            potential = potential_field(stars[i,0], stars[i,1], masses)
            esc_vel = escape_velocity(stars[i,0], stars[i,1], masses)
            recording_data.append([time_val, stars[i,0], stars[i,1], stars[i,2], stars[i,3], ax, ay, accel_mag, potential, esc_vel])

    # Draw trails with glow
    for i in range(len(stars)):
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
        y_offset += draw_text(screen, "S: Solar system mode", 10, y_offset)
        y_offset += draw_text(screen, "I: Toggle integrator", 10, y_offset)
        y_offset += draw_text(screen, "B: Toggle Barnes-Hut", 10, y_offset)
        y_offset += draw_text(screen, "G: Toggle star-star gravity", 10, y_offset)
        y_offset += draw_text(screen, "T: Toggle adaptive timestep", 10, y_offset)
        y_offset += draw_text(screen, "C: Toggle collisions", 10, y_offset)
        y_offset += draw_text(screen, "X: Clear all", 10, y_offset)
        y_offset += draw_text(screen, "H: Toggle help", 10, y_offset)
        y_offset += 10
    
    # Show mode
    mode_text = "SOLAR SYSTEM" if solar_system_mode else "N-BODY RANDOM"
    y_offset += draw_text(screen, f"MODE: {mode_text}", 10, y_offset, (255, 200, 100))
    integrator_text = "RK4" if integrator_mode == 'rk4' else "VERLET"
    y_offset += draw_text(screen, f"Integrator: {integrator_text}", 10, y_offset, (200, 200, 255))
    if barnes_hut_mode:
        y_offset += draw_text(screen, f"Barnes-Hut: ON (N={len(stars)})", 10, y_offset, (100, 255, 100))
    if star_gravity_mode:
        y_offset += draw_text(screen, f"Star-Gravity: ON (O(N²))", 10, y_offset, (255, 100, 100))
    if adaptive_timestep_mode:
        y_offset += draw_text(screen, f"Adaptive DT: ON", 10, y_offset, (255, 150, 50))
    if collision_mode:
        y_offset += draw_text(screen, f"Collisions: ON", 10, y_offset, (255, 50, 50))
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
    
    # Show conservation monitoring
    if initial_energy is not None:
        current_energy = compute_total_energy(stars, masses, star_gravity_mode)
        current_momentum = compute_momentum(stars, masses)
        current_angular = compute_angular_momentum(stars, masses)
        
        energy_drift = abs(current_energy - initial_energy) / abs(initial_energy) * 100 if initial_energy != 0 else 0
        momentum_drift = math.sqrt((current_momentum[0] - initial_momentum[0])**2 + (current_momentum[1] - initial_momentum[1])**2)
        angular_drift = abs(current_angular - initial_angular_momentum) / abs(initial_angular_momentum) * 100 if initial_angular_momentum != 0 else 0
        
        y_offset += 10
        y_offset += draw_text(screen, "CONSERVATION:", 10, y_offset, (255, 150, 100))
        y_offset += draw_text(screen, f"Energy drift: {energy_drift:.4f}%", 10, y_offset)
        y_offset += draw_text(screen, f"Momentum drift: {momentum_drift:.4f}", 10, y_offset)
        y_offset += draw_text(screen, f"Angular drift: {angular_drift:.4f}%", 10, y_offset)

    pygame.display.flip()

pygame.quit()
sys.exit()

