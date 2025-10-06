import math
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import deque

PORT = 'COM11'
BAUD = 115200
WINDOW = 200

ser = serial.Serial(PORT, BAUD, timeout=1)

pitch_buf = deque(maxlen=WINDOW)
roll_buf = deque(maxlen=WINDOW)
x_idx = deque(maxlen=WINDOW)

fig = plt.figure(figsize=(10,6))
ax1 = fig.add_subplot(2,1,1)
line_pitch, = ax1.plot([], [], label="Pitch (°)")
line_roll, = ax1.plot([], [], label="Roll (°)")
ax1.set_xlim(0, WINDOW)
ax1.set_ylim(-90, 90)
ax1.set_xlabel("Samples")
ax1.set_ylabel("Angle (°)")
ax1.set_title("MPU6050 Pitch & Roll")
ax1.legend(loc="upper right")

ax2 = fig.add_subplot(2,1,2, projection='3d')
ax2.set_xlim(-1, 1)
ax2.set_ylim(-1, 1)
ax2.set_zlim(-0.5, 0.5)
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.set_title("3D Orientation")

w, l, h = 0.5, 0.7, 0.05
vertices = np.array([
    [-w, -l, -h], [w, -l, -h], [w, l, -h], [-w, l, -h],
    [-w, -l, h],  [w, -l, h],  [w, l, h],  [-w, l, h]
])
faces = [
    [vertices[0], vertices[1], vertices[2], vertices[3]],
    [vertices[4], vertices[5], vertices[6], vertices[7]],
    [vertices[0], vertices[1], vertices[5], vertices[4]],
    [vertices[1], vertices[2], vertices[6], vertices[5]],
    [vertices[2], vertices[3], vertices[7], vertices[6]],
    [vertices[3], vertices[0], vertices[4], vertices[7]],
]
cube = Poly3DCollection(faces, facecolors='cyan', edgecolors='r', alpha=0.6)
ax2.add_collection3d(cube)

def parse_line(line):
    try:
        parts = line.strip().split(',')
        if len(parts) != 2:
            return None, None
        pitch = float(parts[0])
        roll = float(parts[1])
        return pitch, roll
    except:
        return None, None

def rotation_matrix(roll, pitch):
    r = math.radians(roll)
    p = math.radians(pitch)
    Rx = np.array([[1,0,0],[0,math.cos(p),-math.sin(p)],[0,math.sin(p),math.cos(p)]])
    Ry = np.array([[math.cos(r),0,math.sin(r)],[0,1,0],[-math.sin(r),0,math.cos(r)]])
    return Ry @ Rx

def init():
    line_pitch.set_data([], [])
    line_roll.set_data([], [])
    return line_pitch, line_roll, cube

def update(frame):
    for _ in range(5):
        raw = ser.readline().decode(errors='ignore')
        if not raw:
            break
        pitch, roll = parse_line(raw)
        if pitch is None:
            continue
        pitch_buf.append(pitch)
        roll_buf.append(roll)
        x_idx.append(len(x_idx)+1 if x_idx else 1)
    
    xs = list(range(len(x_idx)))
    line_pitch.set_data(xs, list(pitch_buf))
    line_roll.set_data(xs, list(roll_buf))
    ax1.set_xlim(max(0,len(xs)-WINDOW), max(WINDOW,len(xs)))

    if pitch_buf:
        R = rotation_matrix(roll_buf[-1], pitch_buf[-1])
        transformed = np.dot(vertices, R.T)
        cube.set_verts([
            [transformed[i] for i in [0,1,2,3]],
            [transformed[i] for i in [4,5,6,7]],
            [transformed[i] for i in [0,1,5,4]],
            [transformed[i] for i in [1,2,6,5]],
            [transformed[i] for i in [2,3,7,6]],
            [transformed[i] for i in [3,0,4,7]],
        ])
    
    return line_pitch, line_roll, cube

ani = animation.FuncAnimation(fig, update, init_func=init, interval=30, blit=False)
plt.tight_layout()
plt.show()
