# ToyCraft 3D

![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat&logo=cplusplus&logoColor=white) ![OpenGL](https://img.shields.io/badge/OpenGL-5586A4?style=flat&logo=opengl&logoColor=white)

A 3D toy assembly game in C++ and OpenGL. Pick up loose parts, line them up with the target and snap them into place against the clock.

![Workbench](screenshots/workbench.png)

## Features

- Two levels: a six-part robot and a car
- Mouse picking, with keyboard movement and rotation
- Snapping checks both position and angle
- Finished toys come to life: the robot celebrates and the car drives a test lap
- Timer, score, pause and restart

| Robot celebration | Car assembly |
| --- | --- |
| ![Robot](screenshots/robot-celebration.png) | ![Car](screenshots/car-assembly.png) |

## Controls

| Input | Action |
| --- | --- |
| Right drag / wheel | Orbit / zoom |
| Left click | Select a part |
| A D, Q E, W S | Move along X, Y, Z |
| I K, J L, U O | Rotate around X, Y, Z |
| F | Fine steps |
| P | Pause |
| Backspace | Restart the current toy |
| Esc | Exit |

## Build

Needs Visual Studio 2022 (C++ desktop workload, v143, Windows SDK 10.0.22621.0), CMake and the FreeGLUT 3.8.0 source.

```powershell
.\tools\prepare-freeglut.ps1 -Source "path\to\freeglut-3.8.0"
```

Then open `ToyCraft3D.sln`, choose **Release x64** and press **Ctrl+F5**.

## Tech

C++17, OpenGL 3.3 Core, GLSL shaders, FreeGLUT
