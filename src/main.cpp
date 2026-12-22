// ToyCraft 3D | Single-file walkthrough
// Start at main() to see how FreeGLUT connects input, simulation and rendering.
// In Visual Studio, use Edit > Outlining to collapse or expand the sections below.

#include <GL/freeglut.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#pragma region Vectors, transformations and orbit camera
// Vectors, transformations and orbit camera

constexpr float pi = 3.14159265f;
inline float radians(float degrees) { return degrees * pi / 180.f; }
struct Vec3 { float x{}, y{}, z{}; };
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline float dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline Vec3 unit(Vec3 a) {
    float length = std::sqrt(dot(a,a));
    return {a.x/length,a.y/length,a.z/length};
}

// Column-major storage, column vectors. A * B applies B first.
struct Mat4 {
    float m[16]{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
};
inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 out;
    for (int col=0; col<4; ++col)
        for (int row=0; row<4; ++row) {
            float sum=0;
            for (int k=0; k<4; ++k) sum += a.m[4*k+row]*b.m[4*col+k];
            out.m[4*col+row]=sum;
        }
    return out;
}
inline Mat4 translate(Vec3 v) {
    Mat4 m;
    m.m[12]=v.x; m.m[13]=v.y; m.m[14]=v.z;
    return m;
}
inline Mat4 scale(Vec3 v) {
    Mat4 m;
    m.m[0]=v.x; m.m[5]=v.y; m.m[10]=v.z;
    return m;
}
inline Mat4 rotateX(float deg) {
    float c=std::cos(radians(deg)), s=std::sin(radians(deg));
    return {{1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1}};
}
inline Mat4 rotateY(float deg) {
    float c=std::cos(radians(deg)), s=std::sin(radians(deg));
    return {{c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1}};
}
inline Mat4 rotateZ(float deg) {
    float c=std::cos(radians(deg)), s=std::sin(radians(deg));
    return {{c,s,0,0, -s,c,0,0, 0,0,1,0, 0,0,0,1}};
}
inline Mat4 perspective(float aspect) {
    float f=1.f/std::tan(radians(39.f)*0.5f);
    // Preserve the full bench width on narrow windows while keeping square pixels.
    if (aspect < 16.f/9.f) f *= aspect / (16.f/9.f);
    constexpr float nearPlane=0.15f, farPlane=55.f;
    return {{f/aspect,0,0,0, 0,f,0,0, 0,0,(farPlane+nearPlane)/(nearPlane-farPlane),-1,
             0,0,2*nearPlane*farPlane/(nearPlane-farPlane),0}};
}
inline Mat4 lookAt(Vec3 eye, Vec3 target) {
    Vec3 forward=unit(target-eye), right=unit(cross(forward,{0,1,0})), up=cross(right,forward);
    return {{right.x,up.x,-forward.x,0, right.y,up.y,-forward.y,0, right.z,up.z,-forward.z,0,
             -dot(right,eye),-dot(up,eye),dot(forward,eye),1}};
}
struct Pose {
    Vec3 position{}, degrees{};
    Mat4 matrix() const {
        return translate(position)*rotateZ(degrees.z)*rotateY(degrees.y)*rotateX(degrees.x);
    }
};

struct OrbitCamera {
    Vec3 target{0,2.17f,-0.35f};
    float yaw=5, elevation=23, distance=9.1f;
    Vec3 eye() const {
        float horizontal=distance*std::cos(radians(elevation));
        return target+Vec3{horizontal*std::sin(radians(yaw)),distance*std::sin(radians(elevation)),
                           horizontal*std::cos(radians(yaw))};
    }
    void drag(int dx,int dy) {
        yaw=std::clamp(yaw-0.32f*dx,-65.f,65.f);
        elevation=std::clamp(elevation+0.28f*dy,9.f,68.f);
    }
    void zoom(int steps) { distance=std::clamp(distance*std::pow(0.90f,float(steps)),5.f,13.f); }
};

#pragma endregion

#pragma region OpenGL context and function loading
// OpenGL context and function loading

namespace gl {
constexpr GLenum arrayBuffer = 0x8892, elementBuffer = 0x8893, staticDraw = 0x88E4;
constexpr GLenum vertexShader = 0x8B31, fragmentShader = 0x8B30;
constexpr GLenum compileStatus = 0x8B81, linkStatus = 0x8B82;
inline void (APIENTRY *GenVertexArrays)(GLsizei, GLuint*) = nullptr;
inline void (APIENTRY *BindVertexArray)(GLuint) = nullptr;
inline void (APIENTRY *DeleteVertexArrays)(GLsizei, const GLuint*) = nullptr;
inline void (APIENTRY *GenBuffers)(GLsizei, GLuint*) = nullptr;
inline void (APIENTRY *BindBuffer)(GLenum, GLuint) = nullptr;
inline void (APIENTRY *BufferData)(GLenum, std::ptrdiff_t, const void*, GLenum) = nullptr;
inline void (APIENTRY *DeleteBuffers)(GLsizei, const GLuint*) = nullptr;
inline void (APIENTRY *EnableVertexAttribArray)(GLuint) = nullptr;
inline void (APIENTRY *VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*) = nullptr;
inline GLuint (APIENTRY *CreateShader)(GLenum) = nullptr;
inline void (APIENTRY *ShaderSource)(GLuint, GLsizei, const char* const*, const GLint*) = nullptr;
inline void (APIENTRY *CompileShader)(GLuint) = nullptr;
inline void (APIENTRY *GetShaderiv)(GLuint, GLenum, GLint*) = nullptr;
inline void (APIENTRY *GetShaderInfoLog)(GLuint, GLsizei, GLsizei*, char*) = nullptr;
inline void (APIENTRY *DeleteShader)(GLuint) = nullptr;
inline GLuint (APIENTRY *CreateProgram)() = nullptr;
inline void (APIENTRY *AttachShader)(GLuint, GLuint) = nullptr;
inline void (APIENTRY *LinkProgram)(GLuint) = nullptr;
inline void (APIENTRY *GetProgramiv)(GLuint, GLenum, GLint*) = nullptr;
inline void (APIENTRY *GetProgramInfoLog)(GLuint, GLsizei, GLsizei*, char*) = nullptr;
inline void (APIENTRY *UseProgram)(GLuint) = nullptr;
inline void (APIENTRY *DeleteProgram)(GLuint) = nullptr;
inline GLint (APIENTRY *GetUniformLocation)(GLuint, const char*) = nullptr;
inline void (APIENTRY *UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat*) = nullptr;
inline void (APIENTRY *Uniform3f)(GLint, GLfloat, GLfloat, GLfloat) = nullptr;
inline void (APIENTRY *Uniform1f)(GLint, GLfloat) = nullptr;
inline void (APIENTRY *GenerateMipmap)(GLenum) = nullptr;
bool initialize();
}

namespace gl {
template<class Function>
bool load(Function& function, const char* name) {
    auto address = glutGetProcAddress(name);
    // Both pointers use the Windows OpenGL calling convention.
    static_assert(sizeof(function) == sizeof(address));
    std::memcpy(&function, &address, sizeof(function));
    if (!function) std::fprintf(stderr, "Missing entry point: %s\n", name);
    return function != nullptr;
}

bool initialize() {
    GLint major{}, minor{}, profile{};
    glGetIntegerv(0x821B, &major);
    glGetIntegerv(0x821C, &minor);
    glGetIntegerv(0x9126, &profile);
    std::printf("OpenGL %s | GLSL %s | %s | %s | profile %d\n", glGetString(GL_VERSION),
                glGetString(0x8B8C), glGetString(GL_VENDOR), glGetString(GL_RENDERER), profile);
    if (major * 10 + minor < 33 || !(profile & 1)) return false;
    return load(GenVertexArrays, "glGenVertexArrays") &&
           load(BindVertexArray, "glBindVertexArray") &&
           load(DeleteVertexArrays, "glDeleteVertexArrays") &&
           load(GenBuffers, "glGenBuffers") &&
           load(BindBuffer, "glBindBuffer") &&
           load(BufferData, "glBufferData") &&
           load(DeleteBuffers, "glDeleteBuffers") &&
           load(EnableVertexAttribArray, "glEnableVertexAttribArray") &&
           load(VertexAttribPointer, "glVertexAttribPointer") &&
           load(CreateShader, "glCreateShader") &&
           load(ShaderSource, "glShaderSource") &&
           load(CompileShader, "glCompileShader") &&
           load(GetShaderiv, "glGetShaderiv") &&
           load(GetShaderInfoLog, "glGetShaderInfoLog") &&
           load(DeleteShader, "glDeleteShader") &&
           load(CreateProgram, "glCreateProgram") &&
           load(AttachShader, "glAttachShader") &&
           load(LinkProgram, "glLinkProgram") &&
           load(GetProgramiv, "glGetProgramiv") &&
           load(GetProgramInfoLog, "glGetProgramInfoLog") &&
           load(UseProgram, "glUseProgram") &&
           load(DeleteProgram, "glDeleteProgram") &&
           load(GetUniformLocation, "glGetUniformLocation") &&
           load(UniformMatrix4fv, "glUniformMatrix4fv") &&
           load(Uniform3f, "glUniform3f") &&
           load(Uniform1f, "glUniform1f") &&
           load(GenerateMipmap, "glGenerateMipmap");
}
}

#pragma endregion

#pragma region Shader program and lighting
// Shader program and lighting

GLuint buildWorkshopProgram();

namespace {
const char* vertexSource = R"(#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
uniform mat4 model, view, projection;
out vec3 worldPosition, worldNormal;
out vec2 surfaceUV;
void main() {
    vec4 world = model * vec4(position, 1);
    worldPosition = world.xyz;
    worldNormal = transpose(inverse(mat3(model))) * normal;
    surfaceUV = uv;
    gl_Position = projection * view * world;
})";
const char* fragmentSource = R"(#version 330 core
in vec3 worldPosition, worldNormal;
in vec2 surfaceUV;
uniform vec3 color, eye;
uniform float gloss, highlight, tiling, mode;
uniform sampler2D surface;
out vec4 pixel;
void main() {
    if (mode == 1.0) { pixel = vec4(color,1); return; }
    if (mode == 2.0) { pixel = texture(surface,surfaceUV); return; }
    if (mode == 3.0) {
        float stripe = mod(floor(gl_FragCoord.x)+floor(gl_FragCoord.y),8.0);
        pixel = vec4(color,highlight * (stripe<2.0 ? 1.0 : 0.55));
        return;
    }
    vec3 n = normalize(worldNormal);
    vec3 l = normalize(vec3(-3, 9, 5) - worldPosition);
    vec3 v = normalize(eye - worldPosition);
    float diffuse = max(dot(n, l), 0.0);
    float specular = diffuse > 0.0 ? pow(max(dot(reflect(-l,n),v),0.0), gloss) : 0.0;
    vec3 base = color * texture(surface, surfaceUV * tiling).rgb;
    float sky = 0.5 + 0.5*n.y;
    vec3 ambient = mix(vec3(0.29,0.31,0.34),vec3(0.48,0.50,0.50),sky);
    vec3 warmKey = vec3(0.58,0.56,0.52) * diffuse;
    pixel = vec4(base*(ambient+warmKey) + vec3(highlight*specular),1);
})";

GLuint compile(GLenum type, const char* source) {
    GLuint shader = gl::CreateShader(type);
    gl::ShaderSource(shader, 1, &source, nullptr);
    gl::CompileShader(shader);
    GLint ok{};
    gl::GetShaderiv(shader, gl::compileStatus, &ok);
    if (ok) return shader;
    char log[4096]{};
    gl::GetShaderInfoLog(shader, sizeof(log), nullptr, log);
    std::fprintf(stderr, "Shader compile failed: %s\n", log);
    gl::DeleteShader(shader);
    return 0;
}
}

GLuint buildWorkshopProgram() {
    GLuint vs = compile(gl::vertexShader, vertexSource);
    GLuint fs = compile(gl::fragmentShader, fragmentSource);
    GLuint program = 0;
    if (vs && fs) {
        program = gl::CreateProgram();
        gl::AttachShader(program, vs);
        gl::AttachShader(program, fs);
        gl::LinkProgram(program);
        GLint ok{};
        gl::GetProgramiv(program, gl::linkStatus, &ok);
        if (!ok) {
            char log[4096]{};
            gl::GetProgramInfoLog(program, sizeof(log), nullptr, log);
            std::fprintf(stderr, "Program link failed: %s\n", log);
            gl::DeleteProgram(program);
            program = 0;
        }
    }
    if (vs) gl::DeleteShader(vs);
    if (fs) gl::DeleteShader(fs);
    return program;
}

#pragma endregion

#pragma region Procedural meshes
// Procedural meshes

enum class Shape { Box, Plane, Cylinder, Sphere, Count };
struct Mesh { GLuint vao{}, vertices{}, indices{}; GLsizei count{}; };
Mesh createMesh(Shape shape);
void releaseMesh(Mesh& mesh);

namespace {
struct Vertex { Vec3 position, normal; float u,v; };
struct Geometry {
    std::vector<Vertex> vertices;
    std::vector<unsigned> indices;

    void quad(unsigned a,unsigned b,unsigned c,unsigned d) {
        indices.insert(indices.end(),{a,b,c,a,c,d});
    }
    void face(Vec3 a,Vec3 b,Vec3 c,Vec3 d) {
        unsigned start=static_cast<unsigned>(vertices.size());
        Vec3 normal=unit(cross(b-a,c-a));
        vertices.insert(vertices.end(),{{a,normal,0,0},{b,normal,1,0},{c,normal,1,1},{d,normal,0,1}});
        quad(start,start+1,start+2,start+3);
    }
};
void box(Geometry& g,bool plane) {
    constexpr float h=0.5f;
    float y=plane?0.f:h;
    g.face({-h,y,h},{h,y,h},{h,y,-h},{-h,y,-h});
    if (plane) return;
    g.face({-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h});
    g.face({h,-h,-h},{-h,-h,-h},{-h,h,-h},{h,h,-h});
    g.face({h,-h,h},{h,-h,-h},{h,h,-h},{h,h,h});
    g.face({-h,-h,-h},{-h,-h,h},{-h,h,h},{-h,h,-h});
    g.face({-h,-h,-h},{h,-h,-h},{h,-h,h},{-h,-h,h});
}
void roundMesh(Geometry& g,bool sphere) {
    constexpr unsigned slices=36;
    unsigned rows=sphere?20:1;
    for(unsigned j=0;j<=rows;++j) {
        float v=float(j)/rows, latitude=pi*(v-0.5f);
        for(unsigned i=0;i<=slices;++i) {
            float u=float(i)/slices, a=2*pi*u;
            Vec3 n{std::cos(a),0,std::sin(a)};
            Vec3 p{0.5f*n.x,v-0.5f,0.5f*n.z};
            if(sphere) {
                n={n.x*std::cos(latitude),std::sin(latitude),n.z*std::cos(latitude)};
                p={0.5f*n.x,0.5f*n.y,0.5f*n.z};
            }
            g.vertices.push_back({p,n,u,v});
            if(i<slices && j<rows) {
                unsigned k=j*(slices+1)+i;
                g.quad(k,k+slices+1,k+slices+2,k+1);
            }
        }
    }
    if(sphere) return;
    // Separate cap vertices preserve the sharp edge and radial UVs.
    for(float sign:{-1.f,1.f}) {
        unsigned center=static_cast<unsigned>(g.vertices.size());
        Vec3 n{0,sign,0};
        g.vertices.push_back({{0,sign*0.5f,0},n,0.5f,0.5f});
        for(unsigned i=0;i<=slices;++i) {
            float a=2*pi*i/slices, x=0.5f*std::cos(a), z=0.5f*std::sin(a);
            g.vertices.push_back({{x,sign*0.5f,z},n,x+0.5f,z+0.5f});
            if(i>0) {
                unsigned k=center+i;
                if(sign>0) g.indices.insert(g.indices.end(),{center,k+1,k});
                else g.indices.insert(g.indices.end(),{center,k,k+1});
            }
        }
    }
}
}

Mesh createMesh(Shape shape) {
    Geometry g;
    if(shape==Shape::Box || shape==Shape::Plane) box(g,shape==Shape::Plane);
    else roundMesh(g,shape==Shape::Sphere);
    Mesh mesh;
    gl::GenVertexArrays(1,&mesh.vao);
    gl::BindVertexArray(mesh.vao);
    gl::GenBuffers(1,&mesh.vertices);
    gl::BindBuffer(gl::arrayBuffer,mesh.vertices);
    gl::BufferData(gl::arrayBuffer,g.vertices.size()*sizeof(Vertex),g.vertices.data(),gl::staticDraw);
    gl::GenBuffers(1,&mesh.indices);
    gl::BindBuffer(gl::elementBuffer,mesh.indices);
    gl::BufferData(gl::elementBuffer,g.indices.size()*sizeof(unsigned),g.indices.data(),gl::staticDraw);
    const size_t offsets[]={offsetof(Vertex,position),offsetof(Vertex,normal),offsetof(Vertex,u)};
    for(unsigned i=0;i<3;++i) {
        gl::EnableVertexAttribArray(i);
        gl::VertexAttribPointer(i,i==2?2:3,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(offsets[i]));
    }
    mesh.count=static_cast<GLsizei>(g.indices.size());
    return mesh;
}
void releaseMesh(Mesh& mesh) {
    gl::DeleteVertexArrays(1,&mesh.vao);
    gl::DeleteBuffers(1,&mesh.vertices);
    gl::DeleteBuffers(1,&mesh.indices);
    mesh={};
}

#pragma endregion

#pragma region Materials, textures and rendering
// Materials, textures and rendering

enum class Surface { Plain, Wood, Tiles, CuttingMat, Pegboard, Sign, Parts, Build, Display, Count };
namespace paint {
constexpr Vec3 ink{0.095f,0.17f,0.21f}, teal{0.12f,0.65f,0.62f}, coral{0.99f,0.37f,0.24f},
    gold{1.f,0.73f,0.21f}, ivory{0.99f,0.94f,0.79f}, blue{0.25f,0.54f,0.74f},
    wood{0.86f,0.60f,0.37f}, white{1,1,1}, steel{0.56f,0.66f,0.68f};
}
struct Material {
    Vec3 color;
    Surface surface=Surface::Plain;
    float tiling=1, gloss=28, highlight=0.12f;
    int pickId=0;
    bool guide=false;
};
class Renderer {
public:
    bool initialize();
    void begin(const Mat4& view,const Mat4& projection,Vec3 eye,bool idPass=false);
    float viewDepth(Vec3 p) const { return -(viewTransform.m[2]*p.x+viewTransform.m[6]*p.y+viewTransform.m[10]*p.z); }
    void overlay(GLuint texture) const;
    void draw(Shape shape,const Mat4& transform,Material material) const;
    void close();
private:
    GLuint program{};
    Mesh meshes[static_cast<int>(Shape::Count)]{};
    GLuint textures[static_cast<int>(Surface::Count)]{};
    Mat4 viewTransform;
    bool picking=false;
    GLint mode{},model{},viewMatrix{},projectionMatrix{},eyePosition{},color{},gloss{},highlight{},tiling{};
};
GLuint createSurface(Surface surface);

// Five columns per character, low bit at the top of the sign.
const unsigned char* glyph(char c) {
    static const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789-+./:|!,";
    static const unsigned char font[][5]={
        {126,9,9,9,126},{127,73,73,73,54},{62,65,65,65,34},{127,65,65,34,28},
        {127,73,73,73,65},{127,9,9,9,1},{62,65,73,73,122},{127,8,8,8,127},
        {65,65,127,65,65},{32,64,65,63,1},{127,8,20,34,65},{127,64,64,64,64},
        {127,2,12,2,127},{127,4,8,16,127},{62,65,65,65,62},{127,9,9,9,6},
        {62,65,81,33,94},{127,9,25,41,70},{38,73,73,73,50},{1,1,127,1,1},
        {63,64,64,64,63},{31,32,64,32,31},{127,32,24,32,127},{99,20,8,20,99},
        {3,4,120,4,3},{97,81,73,69,67},{0,0,0,0,0},
        {62,81,73,69,62},{0,66,127,64,0},{98,81,73,73,70},{34,65,73,73,54},
        {24,20,18,127,16},{39,69,69,69,57},{60,74,73,73,48},{1,113,9,5,3},
        {54,73,73,73,54},{6,73,73,41,30},{8,8,8,8,8},{8,8,62,8,8},
        {0,96,96,0,0},{32,16,8,4,2},{0,0,36,0,0},{0,0,127,0,0},{0,0,95,0,0},{0,64,32,0,0}};
    const char* found=std::strchr(alphabet,c);
    return font[found?found-alphabet:26];
}
namespace {
Vec3 signPixel(const char* label,int x,int y,int width,int height) {
    int length=static_cast<int>(std::strlen(label)), unit=std::min(width/(6*length+3),height/11);
    int dx=x-(width-(6*length-1)*unit)/2, dy=height-1-y-(height-7*unit)/2;
    if(dx>=0 && dx<6*length*unit && dy>=0 && dy<7*unit) {
        int col=dx/unit%6;
        if(col<5 && (glyph(label[dx/unit/6])[col] & (1<<(dy/unit)))) return paint::ivory;
    }
    return paint::ink;
}
}
GLuint createSurface(Surface surface) {
    bool label=surface>=Surface::Sign;
    int width=label?512:128, height=label?96:128;
    std::vector<unsigned char> data(size_t(width)*height*3);
    const char* labels[]={"TOYCRAFT","PARTS","ASSEMBLY","MODEL"};
    for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
        Vec3 c{1,1,1};
        if(surface==Surface::Wood) {
            float grain=0.91f+0.035f*std::sin(2*pi*(y/8.f+0.36f*std::sin(2*pi*x/128.f)))
                          +0.018f*std::cos(2*pi*(y/4.f+x/128.f));
            float seam=(y==0 || y==64)?0.88f:1.f;
            c={grain*seam,grain*seam,grain*seam};
        } else if(surface==Surface::Tiles) {
            float t=(x<2||y<2)?0.58f:0.83f;
            c={t,t+0.04f,t+0.025f};
        } else if(surface==Surface::CuttingMat) {
            c=(x%16==0 || y%16==0)?Vec3{0.43f,0.64f,0.63f}:Vec3{0.21f,0.43f,0.44f};
        } else if(surface==Surface::Pegboard) {
            int dx=x%16-8,dy=y%16-8;
            c=dx*dx+dy*dy<6?Vec3{0.38f,0.47f,0.46f}:Vec3{0.78f,0.82f,0.75f};
        } else if(label) c=signPixel(labels[static_cast<int>(surface)-static_cast<int>(Surface::Sign)],x,y,width,height);
        size_t i=(size_t(y)*width+x)*3;
        data[i]=static_cast<unsigned char>(255*c.x);
        data[i+1]=static_cast<unsigned char>(255*c.y);
        data[i+2]=static_cast<unsigned char>(255*c.z);
    }
    GLuint texture{};
    glGenTextures(1,&texture);
    glBindTexture(GL_TEXTURE_2D,texture);
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,width,height,0,GL_RGB,GL_UNSIGNED_BYTE,data.data());
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    gl::GenerateMipmap(GL_TEXTURE_2D);
    return texture;
}

inline bool checkGL(const char* stage) {
    const GLenum error = glGetError();
    if (error) std::fprintf(stderr, "%s: GL error %u\n", stage, error);
    return error == GL_NO_ERROR;
}

// Save the actual back buffer for repeatable visual inspection.
inline bool saveFrame(const char* path, int width, int height) {
    std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    if (!checkGL("frame readback")) return false;
    std::ofstream file(path, std::ios::binary);
    file << "P6\n" << width << " " << height << "\n255\n";
    for (int y = height - 1; y >= 0; --y)
        file.write(reinterpret_cast<const char*>(rgb.data() + size_t(y) * width * 3), width * 3);
    return file.good();
}

bool Renderer::initialize() {
    program=buildWorkshopProgram();
    if(!program || !checkGL("compile and link shaders")) return false;
    mode=gl::GetUniformLocation(program,"mode");
    model=gl::GetUniformLocation(program,"model");
    viewMatrix=gl::GetUniformLocation(program,"view");
    projectionMatrix=gl::GetUniformLocation(program,"projection");
    eyePosition=gl::GetUniformLocation(program,"eye");
    color=gl::GetUniformLocation(program,"color");
    gloss=gl::GetUniformLocation(program,"gloss");
    highlight=gl::GetUniformLocation(program,"highlight");
    tiling=gl::GetUniformLocation(program,"tiling");
    for(int i=0;i<static_cast<int>(Shape::Count);++i) meshes[i]=createMesh(static_cast<Shape>(i));
    if(!checkGL("primitive vertex and index buffers")) return false;
    for(int i=0;i<static_cast<int>(Surface::Count);++i) textures[i]=createSurface(static_cast<Surface>(i));
    glEnable(GL_DEPTH_TEST);
    return checkGL("textures and depth state");
}
void Renderer::begin(const Mat4& view,const Mat4& projection,Vec3 eye,bool idPass) {
    viewTransform=view;
    picking=idPass;
    // Mixed edge samples would decode to a different part ID.
    constexpr GLenum multisample=0x809D;
    if(idPass) glDisable(multisample); else glEnable(multisample);
    glClearColor(0.80f,0.87f,0.85f,1);
    if(picking) glClearColor(0,0,0,1);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    gl::UseProgram(program);
    gl::UniformMatrix4fv(viewMatrix,1,GL_FALSE,view.m);
    gl::UniformMatrix4fv(projectionMatrix,1,GL_FALSE,projection.m);
    gl::Uniform3f(eyePosition,eye.x,eye.y,eye.z);
}
void Renderer::draw(Shape shape,const Mat4& transform,Material material) const {
    const Mesh& mesh=meshes[static_cast<int>(shape)];
    gl::UniformMatrix4fv(model,1,GL_FALSE,transform.m);
    gl::Uniform1f(mode,picking?1.f:(material.guide?3.f:0.f));
    if(picking) gl::Uniform3f(color,material.pickId/255.f,0,0);
    else gl::Uniform3f(color,material.color.x,material.color.y,material.color.z);
    gl::Uniform1f(gloss,material.gloss);
    gl::Uniform1f(highlight,material.highlight);
    gl::Uniform1f(tiling,material.tiling);
    glBindTexture(GL_TEXTURE_2D,textures[static_cast<int>(material.surface)]);
    gl::BindVertexArray(mesh.vao);
    glDrawElements(GL_TRIANGLES,mesh.count,GL_UNSIGNED_INT,nullptr);
}
void Renderer::overlay(GLuint texture) const {
    Mat4 identity;
    Mat4 screen=rotateX(90)*scale({2,1,2});
    gl::UniformMatrix4fv(model,1,GL_FALSE,screen.m);
    gl::UniformMatrix4fv(viewMatrix,1,GL_FALSE,identity.m);
    gl::UniformMatrix4fv(projectionMatrix,1,GL_FALSE,identity.m);
    gl::Uniform1f(mode,2);
    glBindTexture(GL_TEXTURE_2D,texture);
    const Mesh& plane=meshes[static_cast<int>(Shape::Plane)];
    gl::BindVertexArray(plane.vao);
    glDrawElements(GL_TRIANGLES,plane.count,GL_UNSIGNED_INT,nullptr);
}
void Renderer::close() {
    for(auto& mesh:meshes) releaseMesh(mesh);
    glDeleteTextures(static_cast<int>(Surface::Count),textures);
    gl::UseProgram(0);
    gl::DeleteProgram(program);
}

#pragma endregion

#pragma region Robot and car components
// Robot and car components

enum class Toy { Robot, Car };
enum class PartKind { Torso, Head, Arm, Leg, Chassis, Cabin, Wheel };
struct Part {
    const char* id;
    PartKind kind;
    int parent;       // Index in this toy, -1 for the root.
    Pose target;      // Assembled pose in parent space.
    Pose current;     // Loose pose in bench space, relative to the bench top.
    bool locked=false;
};
std::vector<Part> makeParts(Toy toy);
enum class PartStyle { Normal, Selected, Locked, Flash, Blueprint, Guide, NearGuide };
void drawPart(const Renderer& r,PartKind kind,const Mat4& parent,PartStyle style=PartStyle::Normal,int id=0);
void drawReference(const Renderer& renderer,const std::vector<Part>& parts,const Mat4& root);


std::vector<Part> makeParts(Toy toy) {
    if(toy==Toy::Robot) return {
        {"torso",PartKind::Torso,-1,{{0,0.96f,0}},{{-2.75f,0.40f,-0.48f},{0,12,0}}},
        {"head",PartKind::Head,0,{{0,0.40f,0}},{{-2.70f,0,0.76f},{0,-6,0}}},
        {"left-arm",PartKind::Arm,0,{{-0.54f,0.22f,0}},{{-1.27f,0.20f,-0.59f},{0,0,-90}}},
        {"right-arm",PartKind::Arm,0,{{0.54f,0.22f,0}},{{0.10f,0.20f,-0.61f},{0,0,90}}},
        {"left-leg",PartKind::Leg,0,{{-0.24f,-0.34f,0}},{{-1.22f,0.62f,0.68f}}},
        {"right-leg",PartKind::Leg,0,{{0.24f,-0.34f,0}},{{-0.27f,0.62f,0.68f}}}
    };
    return {
        {"chassis",PartKind::Chassis,-1,{{0,0.34f,0}},{{-2.7f,0.17f,-0.41f}}},
        {"cabin",PartKind::Cabin,0,{{0,0.16f,-0.14f}},{{-2.68f,0,0.92f}}},
        {"front-left",PartKind::Wheel,0,{{-0.56f,-0.05f,0.59f}},{{-1.22f,0.29f,-0.52f}}},
        {"front-right",PartKind::Wheel,0,{{0.56f,-0.05f,0.59f}},{{-0.20f,0.29f,-0.52f}}},
        {"rear-left",PartKind::Wheel,0,{{-0.56f,-0.05f,-0.59f}},{{-1.22f,0.29f,0.55f}}},
        {"rear-right",PartKind::Wheel,0,{{0.56f,-0.05f,-0.59f}},{{-0.20f,0.29f,0.55f}}}
    };
}

void drawPart(const Renderer& r,PartKind kind,const Mat4& parent,PartStyle style,int id) {
    using namespace paint;
    auto piece=[&](Shape shape,Vec3 pos,Vec3 size,Vec3 color,Mat4 rotation=Mat4{}) {
        Material material{color};
        material.pickId=id;
        if(style==PartStyle::Selected) material.color={0.66f+0.34f*color.x,0.43f+0.37f*color.y,0.09f+0.14f*color.z};
        if(style==PartStyle::Locked) material.color={0.25f+0.35f*color.x,0.64f+0.28f*color.y,0.54f+0.25f*color.z};
        if(style==PartStyle::Flash) material.color={0.18f,1.f,0.25f};
        if(style==PartStyle::Blueprint || style==PartStyle::Guide || style==PartStyle::NearGuide) {
            material.guide=true;
            material.highlight=style==PartStyle::Blueprint?0.22f:0.65f;
            material.color=style==PartStyle::NearGuide?Vec3{1.f,0.82f,0.08f}:Vec3{0.12f,0.90f,1.f};
        }
        r.draw(shape,parent*translate(pos)*rotation*scale(size),material);
    };
    Shape box=Shape::Box, ball=Shape::Sphere, tube=Shape::Cylinder;
    switch(kind) {
    case PartKind::Head:
        piece(box,{0,0.26f,0},{0.84f,0.50f,0.54f},ivory);
        piece(box,{0,0.26f,0.28f},{0.70f,0.32f,0.05f},ink);
        for(float x:{-0.19f,0.19f}) {
            piece(ball,{x,0.28f,0.315f},{0.13f,0.13f,0.065f},teal);
            piece(tube,{x*2.35f,0.25f,0},{0.23f,0.12f,0.23f},gold,rotateZ(90));
        }
        piece(tube,{0,0.57f,0},{0.047f,0.14f,0.047f},ink);
        piece(ball,{0,0.68f,0},{0.14f,0.14f,0.14f},coral);
        break;
    case PartKind::Torso:
        piece(box,{0,0,0},{0.82f,0.69f,0.51f},teal);
        piece(box,{0,-0.22f,0.27f},{0.68f,0.095f,0.04f},ink);
        piece(box,{0,0.09f,0.27f},{0.55f,0.24f,0.04f},ivory);
        for(int i=0;i<3;++i) piece(tube,{-0.17f+i*0.17f,0.09f,0.31f},{0.10f,0.05f,0.10f},
                                    i==0?coral:(i==1?gold:blue),rotateX(90));
        piece(tube,{0,0.37f,0},{0.30f,0.09f,0.30f},ink);
        break;
    case PartKind::Arm:
        piece(ball,{0,0,0},{0.33f,0.33f,0.33f},gold);
        piece(tube,{0,-0.22f,0},{0.20f,0.34f,0.20f},ink);
        piece(box,{0,-0.41f,0},{0.29f,0.26f,0.29f},coral);
        break;
    case PartKind::Leg:
        piece(tube,{0,-0.17f,0},{0.25f,0.36f,0.25f},steel);
        piece(tube,{0,-0.31f,0},{0.30f,0.13f,0.30f},ink);
        piece(box,{0,-0.49f,0.06f},{0.37f,0.26f,0.48f},coral);
        break;
    case PartKind::Chassis:
        piece(box,{0,0,0},{1.02f,0.33f,1.89f},coral);
        piece(box,{0,0.02f,0.95f},{0.85f,0.11f,0.07f},ivory);
        for(float x:{-0.36f,0.36f}) piece(ball,{x,0.10f,0.94f},{0.18f,0.12f,0.08f},gold);
        piece(box,{0,0.17f,0.59f},{0.16f,0.012f,0.65f},ivory);
        break;
    case PartKind::Cabin:
        piece(box,{0,0.18f,0},{0.77f,0.36f,0.83f},blue);
        piece(box,{0,0.37f,0},{0.82f,0.08f,0.88f},ivory);
        piece(box,{0,0.18f,0.425f},{0.66f,0.24f,0.025f},ink);
        break;
    case PartKind::Wheel:
        piece(tube,{0,0,0},{0.58f,0.20f,0.58f},ink,rotateZ(90));
        piece(tube,{0,0,0},{0.30f,0.22f,0.30f},gold,rotateZ(90));
        break;
    }
}
void drawReference(const Renderer& r,const std::vector<Part>& parts,const Mat4& root) {
    std::vector<Mat4> world(parts.size());
    for(size_t i=0;i<parts.size();++i) {
        const Part& part=parts[i];
        const Mat4& parent=part.parent<0?root:world[part.parent];
        world[i]=parent*part.target.matrix();
        drawPart(r,part.kind,world[i]);
    }
}

#pragma endregion

#pragma region Assembly and snap validation
// Assembly and snap validation

struct Fit {
    Vec3 offset; // Target minus current pivot, in bench coordinates.
    float distance, angle;
};
struct Assembly {
    explicit Assembly(Toy kind);
    Toy toy;
    std::vector<Part> parts;
    int selected=-1, placed=0;
    static constexpr float positionTolerance=0.35f, angleTolerance=25.f;
    int lastInstalled=-1;
    double flashSeconds=0;
    bool fine=false;
    static constexpr float approachDistance=0.85f;
    void select(int index);
    Mat4 targetMatrix(int index) const;
    Fit fit(int index) const;
    bool adjust(unsigned char key,float steps=1);
    bool trySnap();
};

Assembly::Assembly(Toy kind):toy(kind),parts(makeParts(kind)) {}

Mat4 Assembly::targetMatrix(int i) const {
    const Part& p=parts[i];
    Mat4 local=p.target.matrix();
    return p.parent<0 ? local : targetMatrix(p.parent)*local;
}
namespace {
Vec3 column(const Mat4& m,int i) { return {m.m[4*i],m.m[4*i+1],m.m[4*i+2]}; }
float angleFromCos(float c) { return std::acos(std::clamp(c,-1.f,1.f))*180.f/pi; }
float rotationDistance(const Mat4& a,const Mat4& b) {
    float trace=0;
    for(int k=0;k<3;++k) trace+=dot(column(a,k),column(b,k));
    return angleFromCos((trace-1.f)*0.5f);
}
}
Fit Assembly::fit(int i) const {
    const Part& p=parts[i];
    Mat4 target=targetMatrix(i), current=p.current.matrix();
    Vec3 offset=column(target,3)-p.current.position;
    float angle=rotationDistance(current,target);
    if(p.kind==PartKind::Wheel) {
        // Both hub faces are identical; the axle is an unoriented line.
        angle=angleFromCos(std::abs(dot(column(current,0),column(target,0))));
    } else if(p.kind==PartKind::Arm) {
        // The square gripper repeats every quarter turn around the arm.
        for(int k=1;k<4;++k) angle=std::min(angle,rotationDistance(current,target*rotateY(90.f*k)));
    }
    return {offset,std::sqrt(dot(offset,offset)),angle};
}
void Assembly::select(int i) {
    selected=i>=0 && i<static_cast<int>(parts.size()) && !parts[i].locked ? i : -1;
}
bool Assembly::trySnap() {
    if(selected<0 || parts[selected].locked) return false;
    Fit error=fit(selected);
    if(error.distance>positionTolerance || error.angle>angleTolerance) return false;
    Part& part=parts[selected];
    part.current=part.target; // Locked poses use parent space, exactly like the reference model.
    lastInstalled=selected;
    flashSeconds=1.2;
    part.locked=true;
    selected=-1;
    ++placed;
    return true;
}
bool Assembly::adjust(unsigned char key,float steps) {
    if(selected<0 || parts[selected].locked) return false;
    Pose& p=parts[selected].current;
    float step=fine?0.025f:0.1f, turn=fine?2.f:10.f;
    step*=steps;
    turn*=steps;
    switch(std::tolower(key)) {
    case 'a': p.position.x-=step; break;
    case 'd': p.position.x+=step; break;
    case 'q': p.position.y-=step; break;
    case 'e': p.position.y+=step; break;
    case 'w': p.position.z-=step; break;
    case 's': p.position.z+=step; break;
    case 'i': p.degrees.x+=turn; break;
    case 'k': p.degrees.x-=turn; break;
    case 'j': p.degrees.y+=turn; break;
    case 'l': p.degrees.y-=turn; break;
    case 'u': p.degrees.z+=turn; break;
    case 'o': p.degrees.z-=turn; break;
    default: return false;
    }
    p.position.x=std::clamp(p.position.x,-3.8f,1.4f);
    p.position.y=std::clamp(p.position.y,0.f,2.6f);
    p.position.z=std::clamp(p.position.z,-1.35f,1.35f);
    trySnap();
    return true;
}

#pragma endregion

#pragma region Game states, timer and scoring
// Game states, timer and scoring

enum class Screen { Menu, Instructions, Robot, Celebration, Transition, Car, Track, Over, Results, Paused };
struct LevelRules { double seconds; int points; };
constexpr LevelRules robotRules{600,100}, carRules{600,150};
constexpr int pointsPerSecond=2;
constexpr double celebrationSeconds=4, lapSeconds=8;

struct Game {
    Screen screen=Screen::Menu, suspended=Screen::Menu;
    Assembly assembly{Toy::Robot};
    double remaining=0, showTime=0;
    int bank=0, bonus=0;

    bool assembling() const { return screen==Screen::Robot || screen==Screen::Car; }
    Screen visibleScene() const { return screen==Screen::Paused?suspended:screen; }
    LevelRules rules() const { return assembly.toy==Toy::Robot?robotRules:carRules; }
    int levelScore() const { return assembly.placed*rules().points+bonus; }
    int score() const { return bank+levelScore(); }
    void startLevel(Toy toy);
    void enter();
    void pause();
    void advance(double seconds);
    bool adjust(unsigned char key,float steps=1);
};

void Game::startLevel(Toy toy) {
    assembly=Assembly(toy);
    LevelRules rule=rules();
    remaining=rule.seconds;
    showTime=0;
    bonus=0;
    if(toy==Toy::Robot) bank=0;
    screen=toy==Toy::Robot?Screen::Robot:Screen::Car;
}
void Game::enter() {
    switch(screen) {
    case Screen::Menu: case Screen::Results: startLevel(Toy::Robot); break;
    case Screen::Over: startLevel(assembly.toy); break;
    case Screen::Instructions: screen=Screen::Menu; break;
    case Screen::Transition:
        bank=levelScore();
        startLevel(Toy::Car);
        break;
    default: break;
    }
}
void Game::pause() {
    if(screen==Screen::Paused) screen=suspended;
    else if(assembling() || screen==Screen::Celebration || screen==Screen::Track) {
        suspended=screen;
        screen=Screen::Paused;
    }
}
void Game::advance(double seconds) {
    if(!std::isfinite(seconds) || seconds<=0) return;
    if(assembling() || screen==Screen::Celebration || screen==Screen::Track)
        assembly.flashSeconds=std::max(0.0,assembly.flashSeconds-seconds);
    if(assembling()) {
        remaining=std::max(0.0,remaining-seconds);
        if(remaining==0) screen=Screen::Over;
    } else if(screen==Screen::Celebration || screen==Screen::Track) {
        bool robot=screen==Screen::Celebration;
        showTime=std::min(showTime+seconds,robot?celebrationSeconds:lapSeconds);
        if(showTime>=(robot?celebrationSeconds:lapSeconds)) screen=robot?Screen::Transition:Screen::Results;
    }
}
bool Game::adjust(unsigned char key,float steps) {
    if(!assembling() || !assembly.adjust(key,steps)) return false;
    if(assembly.placed==static_cast<int>(assembly.parts.size())) {
        bonus=pointsPerSecond*static_cast<int>(std::floor(remaining));
        showTime=0;
        screen=assembly.toy==Toy::Robot?Screen::Celebration:Screen::Track;
    }
    return true;
}

#pragma endregion

#pragma region Hierarchical animation and test track
// Hierarchical animation and test track

Mat4 robotJoint(const Part& part,float seconds);
Mat4 carPath(float seconds);
float wheelAngle(float seconds,float localX);
void drawDemoToy(const Renderer& r,const Assembly& assembly,Mat4 root,float seconds);
void drawTrack(const Renderer& r,const Assembly& assembly,float seconds);


namespace {
constexpr float pathRadius=2.15f, carScale=0.79f, wheelRadius=0.29f;
float phase(float seconds) { return seconds*2*pi/static_cast<float>(lapSeconds); }
}
Mat4 robotJoint(const Part& p,float t) {
    float beat=std::sin(2*pi*t);
    float side=p.target.position.x<0?-1.f:1.f;
    float ramp=std::clamp(std::min(t,float(celebrationSeconds)-t)/0.40f,0.f,1.f);
    float envelope=ramp*ramp*(3-2*ramp);
    switch(p.kind) {
    case PartKind::Torso: return translate({0,0.12f*beat*beat,0})*rotateY(10*beat);
    case PartKind::Head: return rotateY(28*std::sin(pi*t));
    case PartKind::Arm: return rotateZ(side*envelope*(74+42*beat))*rotateX(14*beat);
    case PartKind::Leg: return rotateX(side*19*beat);
    default: return {};
    }
}
Mat4 carPath(float t) {
    float angle=phase(t);
    return translate({pathRadius*std::cos(angle),0.10f,pathRadius*std::sin(angle)})*
           rotateY(-angle*180/pi)*scale({carScale,carScale,carScale});
}
float wheelAngle(float t,float localX) {
    float distance=(pathRadius+carScale*localX)*phase(t);
    return distance/(carScale*wheelRadius)*180/pi;
}
void drawDemoToy(const Renderer& r,const Assembly& assembly,Mat4 root,float seconds) {
    using namespace paint;
    std::vector<Mat4> world(assembly.parts.size());
    for(size_t i=0;i<world.size();++i) {
        const Part& p=assembly.parts[i];
        const Mat4 parent=p.parent<0?root:world[p.parent];
        Mat4 joint;
        if(assembly.toy==Toy::Robot) joint=robotJoint(p,seconds);
        else if(p.kind==PartKind::Wheel) joint=rotateX(wheelAngle(seconds,p.current.position.x));
        world[i]=parent*p.current.matrix()*joint;
        drawPart(r,p.kind,world[i],static_cast<int>(i)==assembly.lastInstalled && assembly.flashSeconds>0?PartStyle::Flash:PartStyle::Normal);
        if(p.kind==PartKind::Wheel) {
            // Temporary hub stripes make the rotation of the symmetric wheels observable.
            r.draw(Shape::Box,world[i]*scale({0.225f,0.04f,0.25f}),{ink});
        }
    }
}
void drawTrack(const Renderer& r,const Assembly& assembly,float t) {
    using namespace paint;
    r.draw(Shape::Plane,scale({32,1,32}),{white,Surface::Tiles,18});
    auto disk=[&](float d,float y,Vec3 color) {
        r.draw(Shape::Cylinder,translate({0,y,0})*scale({d,0.06f,d}),{color});
    };
    disk(6.30f,0.035f,gold);
    disk(6.15f,0.07f,{0.24f,0.33f,0.37f});
    disk(2.58f,0.085f,ivory);
    disk(2.43f,0.10f,teal);
    for(int i=0;i<32;++i) {
        float degrees=i*360.f/32;
        r.draw(Shape::Box,rotateY(degrees)*translate({2.92f,0.105f,0})*scale({0.042f,0.012f,0.29f}),{ivory});
    }
    for(int x=0;x<6;++x) for(int z=0;z<2;++z) {
        Vec3 c=(x+z)%2?ivory:steel;
        r.draw(Shape::Box,translate({1.53f+0.24f*x,0.107f,0.12f*z})*scale({0.24f,0.013f,0.12f}),{c});
    }
    // Two marshal cones frame the finish line outside the driving lane.
    for(float z:{-0.32f,0.48f}) {
        r.draw(Shape::Box,translate({3.24f,0.04f,z})*scale({0.24f,0.08f,0.24f}),{ink});
        r.draw(Shape::Cylinder,translate({3.24f,0.19f,z})*scale({0.14f,0.24f,0.14f}),{coral});
        r.draw(Shape::Cylinder,translate({3.24f,0.23f,z})*scale({0.145f,0.055f,0.145f}),{ivory});
    }
    drawDemoToy(r,assembly,carPath(t),t);
}

#pragma endregion

#pragma region Workshop and transparent blueprints
// Workshop and transparent blueprints

void drawWorkshop(const Renderer& renderer,const Assembly& assembly,bool picking=false,float celebrationTime=-1);


void drawWorkshop(const Renderer& r,const Assembly& assembly,bool picking,float celebrationTime) {
    using namespace paint;
    auto block=[&](Vec3 p,Vec3 size,Material m) { r.draw(Shape::Box,translate(p)*scale(size),m); };
    auto cylinder=[&](Vec3 p,Vec3 size,Material m) { r.draw(Shape::Cylinder,translate(p)*scale(size),m); };
    auto plaque=[&](Vec3 p,float width,float height,Surface text) {
        r.draw(Shape::Plane,translate(p)*rotateX(90)*scale({width,1,height}),{white,text});
    };
    Material timber{wood,Surface::Wood,1,10,0.035f}, dark{ink}, cream{ivory};
    // A two-tone room surrounds the bench while leaving the camera side open.
    r.draw(Shape::Plane,scale({35,1,35}),{white,Surface::Tiles,22});
    block({0,3,-4.1f},{24,6.0f,0.16f},{{0.87f,0.89f,0.80f}});
    block({0,0.85f,-3.98f},{24,1.70f,0.10f},{teal});
    block({0,1.72f,-3.90f},{24,0.08f,0.13f},cream);
    for(float side:{-1.f,1.f}) block({side*9.f,3,1},{0.20f,6,10.3f},{{0.73f,0.82f,0.78f}});

    block({0,4.28f,-3.92f},{4.25f,0.88f,0.15f},dark);
    plaque({0,4.28f,-3.83f},3.88f,0.76f,Surface::Sign);
    block({0,3.80f,-3.89f},{3.85f,0.06f,0.12f},{gold});

    // Back-wall tool board with hanging mallet, screwdriver and open-ended spanner.
    block({0,2.86f,-3.88f},{3.55f,1.43f,0.12f},timber);
    r.draw(Shape::Plane,translate({0,2.86f,-3.805f})*rotateX(90)*scale({3.42f,1,1.31f}),
           {white,Surface::Pegboard,3});
    for(float x:{-0.94f,0.f,0.96f}) cylinder({x,3.28f,-3.69f},{0.10f,0.10f,0.10f},{gold});
    block({-0.94f,2.81f,-3.64f},{0.13f,0.76f,0.14f},{coral});
    block({-0.94f,3.14f,-3.64f},{0.63f,0.23f,0.22f},{ink});
    cylinder({0,2.68f,-3.64f},{0.18f,0.44f,0.18f},{gold});
    cylinder({0,3.07f,-3.64f},{0.065f,0.38f,0.065f},{steel});
    block({0.96f,2.83f,-3.64f},{0.13f,0.71f,0.10f},{steel});
    for(float side:{-1.f,1.f})
        r.draw(Shape::Box,translate({0.96f+side*0.10f,3.17f,-3.64f})*rotateZ(-side*32)*
               scale({0.12f,0.24f,0.10f}),{steel});

    const Vec3 binColors[]={coral,teal,gold,blue};
    for(int side:{-1,1}) {
        float center=side*4.10f;
        for(int tier=0;tier<2;++tier) {
            float y=2.25f+tier*1.12f;
            block({center,y,-3.47f},{3.62f,0.13f,0.83f},timber);
            for(int j=0;j<3;++j) {
                float x=center+(j-1)*1.07f;
                Vec3 tint=binColors[(tier+j+(side>0?1:0))%4];
                block({x,y+0.30f,-3.46f},{0.89f,0.44f,0.58f},{{0.2f+0.66f*tint.x,0.2f+0.66f*tint.y,0.2f+0.66f*tint.z}});
                block({x,y+0.54f,-3.46f},{0.95f,0.075f,0.64f},{tint});
                block({x,y+0.33f,-3.16f},{0.34f,0.14f,0.018f},cream);
                block({x,y+0.34f,-3.145f},{0.17f,0.035f,0.012f},dark);
            }
        }
    }

    // Top is y=1.8. All loose-part and reference bases account for their support thickness.
    for(float x:{-3.65f,3.65f}) for(float z:{-1.12f,1.12f})
        block({x,0.84f,z},{0.23f,1.68f,0.23f},dark);
    block({0,0.68f,-1.10f},{7.45f,0.15f,0.16f},{teal});
    block({0,1.40f,0},{7.89f,0.43f,2.76f},dark);
    block({0,1.68f,0},{8.20f,0.24f,3.34f},timber);
    block({0,1.64f,1.68f},{8.11f,0.045f,0.025f},{gold});
    // Parts tray, central gridded mat and circular reference pedestal.
    block({-2.85f,1.85f,0},{2.05f,0.10f,2.78f},{steel});
    for(float x:{-3.87f,-1.83f}) block({x,1.95f,0},{0.055f,0.20f,2.79f},{ivory});
    for(float z:{-1.38f,1.38f}) block({-2.85f,1.94f,z},{2.07f,0.18f,0.055f},{ivory});
    block({-0.10f,1.84f,0},{3.18f,0.08f,2.78f},dark);
    r.draw(Shape::Plane,translate({-0.10f,1.884f,0})*scale({3.13f,1,2.73f}),{white,Surface::CuttingMat,2});
    cylinder({2.71f,1.91f,-0.06f},{2.06f,0.22f,2.06f},dark);
    cylinder({2.71f,2.04f,-0.06f},{1.99f,0.06f,1.99f},{gold});
    cylinder({2.71f,2.10f,-0.06f},{1.88f,0.08f,1.88f},cream);
    block({0,1.45f,1.66f},{8.08f,0.30f,0.09f},dark);
    plaque({-2.85f,1.45f,1.71f},1.16f,0.28f,Surface::Parts);
    plaque({0,1.45f,1.71f},1.60f,0.28f,Surface::Build);
    plaque({2.71f,1.45f,1.71f},1.16f,0.28f,Surface::Display);
    const auto& parts=assembly.parts;
    Toy toy=assembly.toy;
    Mat4 bench=translate({0,1.90f,0});
    drawReference(r,parts,translate({2.71f,2.14f,-0.06f})*rotateY(toy==Toy::Robot?-15.f:-32.f));
    if(celebrationTime>=0) { drawDemoToy(r,assembly,bench,celebrationTime); return; }
    for(int i=0;i<static_cast<int>(parts.size());++i) {
        const Part& p=parts[i];
        Mat4 pose=p.current.matrix();
        if(p.locked && p.parent>=0) pose=assembly.targetMatrix(p.parent)*pose;
        PartStyle style=p.locked?PartStyle::Locked:PartStyle::Normal;
        if(i==assembly.selected) style=PartStyle::Selected;
        if(i==assembly.lastInstalled && assembly.flashSeconds>0) style=PartStyle::Flash;
        drawPart(r,p.kind,bench*pose,style,p.locked?0:i+1);
    }
    if(picking) return;
    // Sort sockets along the view axis. Opaque parts already own their depth.
    struct Socket { int index; Mat4 pose; float depth; };
    std::vector<Socket> sockets;
    for(int i=0;i<static_cast<int>(parts.size());++i) {
        if(parts[i].locked) continue;
        Mat4 pose=bench*assembly.targetMatrix(i);
        sockets.push_back({i,pose,r.viewDepth({pose.m[12],pose.m[13],pose.m[14]})});
    }
    std::stable_sort(sockets.begin(),sockets.end(),[](const Socket& a,const Socket& b){ return a.depth>b.depth; });
    if(assembly.selected>=0) {
        Fit fit=assembly.fit(assembly.selected);
        Vec3 from=parts[assembly.selected].current.position;
        // Beads taper toward the selected piece and grow toward its socket.
        int count=static_cast<int>(fit.distance/0.12f);
        for(int n=1;n<count;++n) {
            float t=float(n)/count, size=0.035f+0.045f*t;
            Vec3 p{from.x+t*fit.offset.x,from.y+t*fit.offset.y,from.z+t*fit.offset.z};
            r.draw(Shape::Sphere,bench*translate(p)*scale({size,size,size}),{fit.distance<=Assembly::approachDistance?gold:teal});
        }
    }
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    for(const Socket& socket:sockets) {
        PartStyle style=PartStyle::Blueprint;
        if(socket.index==assembly.selected)
            style=assembly.fit(socket.index).distance<=Assembly::approachDistance?PartStyle::NearGuide:PartStyle::Guide;
        drawPart(r,parts[socket.index].kind,socket.pose,style);
    }
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

#pragma endregion

#pragma region Instructions and gameplay HUD
// Instructions and gameplay HUD

class Hud {
    GLuint texture{};
    std::string previous;
    bool card=false;
    int previousWidth{}, height{};
public:
    int update(const Game& play,int width,int windowHeight);
    void draw(const Renderer& renderer,int width,int windowHeight) const;
    void close() { glDeleteTextures(1,&texture); }
};

const unsigned char* glyph(char c);

int Hud::update(const Game& play,int width,int windowHeight) {
    const Assembly& game=play.assembly;
    card=!play.assembling() && play.screen!=Screen::Track && play.screen!=Screen::Celebration;
    if(card) width=std::min(690,std::max(1,width-32));
    int unit=width>=570 && windowHeight>=450?2:1;
    int margin=std::min(width/4,(card?12:10)*unit);
    int titleScale=card && width>=340?unit+1:unit;
    if(card && play.screen==Screen::Menu && width>=450) titleScale=unit+3;
    const std::string toyName=game.toy==Toy::Robot?"ROBOT":"CAR";

    std::vector<std::string> lines;
    auto wrap=[&](std::string line) {
        int font=lines.empty()?titleScale:unit;
        int capacity=std::max(1,(width-2*margin)/(6*font));
        while(static_cast<int>(line.size())>capacity) {
            size_t cut=line.rfind(' ',capacity);
            if(cut==std::string::npos || cut==0) cut=capacity;
            lines.push_back(line.substr(0,cut));
            line.erase(0,cut+(line[cut]==' '?1:0));
        }
        lines.push_back(line);
    };
    const std::string score="SCORE "+std::to_string(play.score());
    const std::string bonus="TIME BONUS +"+std::to_string(play.bonus);
    switch(play.screen) {
    case Screen::Menu:
        wrap("TOYCRAFT 3D");
        wrap("ASSEMBLY AND TESTING CHALLENGE");
        wrap("Build a robot. Assemble a car. Take it to the track.");
        wrap("ENTER  START GAME    H  INSTRUCTIONS    ESC  EXIT");
        break;
    case Screen::Instructions:
        wrap("WORKSHOP GUIDE");
        wrap("Click a loose part. Match it to its transparent ghost on the center mat.");
        wrap("Follow the dots. Yellow means close. Move or rotate until it snaps and flashes green.");
        wrap("A close fit is enough. Hold keys to travel, tap to nudge. F toggles fine control.");
        wrap("Install all six parts to start the toy test automatically.");
        wrap("MOVE A/D X  Q/E Y  W/S Z   ROTATE I/K X  J/L Y  U/O Z");
        wrap("F FINE    RIGHT DRAG ORBIT    WHEEL ZOOM    P PAUSE");
        wrap("ENTER  RETURN TO MENU");
        break;
    case Screen::Paused:
        wrap("PAUSED  /  "+score);
        wrap("P  RESUME    M  MAIN MENU");
        break;
    case Screen::Celebration:
        wrap("ROBOT COMPLETE  /  VICTORY DANCE");
        if(game.flashSeconds>0) wrap("PART INSTALLED!  6/6 LOCKED");
        wrap(score+"    "+bonus+"    P  PAUSE");
        break;
    case Screen::Transition:
        wrap("LEVEL 1 COMPLETE  /  "+score);
        wrap("NEXT  CAR ASSEMBLY  /  "+std::to_string(int(carRules.seconds))+" SECONDS  /  SIX PARTS");
        wrap("ENTER  BEGIN LEVEL 2");
        break;
    case Screen::Track:
        wrap("CAR COMPLETE  /  TEST LAP");
        if(game.flashSeconds>0) wrap("PART INSTALLED!  6/6 LOCKED");
        wrap(score+"    "+bonus+"    P  PAUSE");
        break;
    case Screen::Over:
        wrap("TIME UP  /  "+toyName);
        wrap(score+"    "+std::to_string(game.placed)+" OF 6 PARTS LOCKED");
        wrap("ENTER  RETRY LEVEL    M  MAIN MENU");
        break;
    case Screen::Results:
        wrap("WORKSHOP COMPLETE");
        wrap("FINAL "+score);
        wrap("ROBOT "+std::to_string(play.bank)+"    CAR "+std::to_string(play.levelScore())+"    BOTH TESTS PASSED");
        wrap("ENTER  PLAY AGAIN    M  MAIN MENU");
        break;
    case Screen::Robot: case Screen::Car: {
    int seconds=static_cast<int>(std::ceil(play.remaining));
    char clock[24];
    std::snprintf(clock,sizeof(clock),"%d:%02d",seconds/60,seconds%60);
    bool urgent=seconds<=20;
    wrap(std::string(game.toy==Toy::Robot?"01 / ROBOT":"02 / CAR")+"     "+(urgent?"LOW TIME  ":"TIME  ")+clock+"     "+score);
    if(game.flashSeconds>0) wrap(std::string("PART INSTALLED!  ")+game.parts[game.lastInstalled].id+" LOCKED");
    wrap(std::to_string(game.placed)+"/6 LOCKED    "+(game.selected<0?"CLICK A PART - BUILD ON THE GHOST":std::string(game.parts[game.selected].id)+"  /  FOLLOW THE DOTS"));
    if(game.selected>=0) {
        Fit f=game.fit(game.selected);
        char hint[100];
        std::snprintf(hint,sizeof(hint),"X %+.2F  Y %+.2F  Z %+.2F   ANGLE %.0F/%.0F DEG",
                      f.offset.x,f.offset.y,f.offset.z,f.angle,game.angleTolerance);

        Vec3 d=f.offset;
        if(f.distance>game.positionTolerance) {
            const char* action=std::abs(d.x)>=std::max(std::abs(d.y),std::abs(d.z))?(d.x>0?"D  RIGHT":"A  LEFT"):
                               std::abs(d.y)>=std::abs(d.z)?(d.y>0?"E  UP":"Q  DOWN"):(d.z>0?"S  FORWARD":"W  BACK");
            wrap(std::string(f.distance<=Assembly::approachDistance?"FINAL ADJUST   ":"MOVE   ")+action+"    /    F  FINE");
        } else wrap("POSITION MATCHED    ROTATE TO ALIGN");
        wrap(hint);
    }
    if(width<760) {
        wrap("MOVE AD QE WS    ROTATE IK JL UO    AXES XYZ");
        wrap(std::string("F FINE ")+(game.fine?"ON":"OFF")+"    P PAUSE    BACKSPACE RETRY");
    } else {
        wrap("MOVE  A/D X  Q/E Y  W/S Z    ROTATE  I/K X  J/L Y  U/O Z");
        wrap(std::string("F FINE ")+(game.fine?"ON":"OFF")+"   CLICK SELECT   RIGHT DRAG ORBIT   WHEEL ZOOM");
        wrap("R CAMERA RESET    P PAUSE    BACKSPACE RESTART    ESC EXIT");
    }
    break;
    }
    }
    std::string key=std::to_string(unit);
    for(const auto& line:lines) key+=line+'\n';
    if(key==previous && previousWidth==width) return height;
    previous=key;
    previousWidth=width;
    int spacing=card?14:10;
    int inset=card?9:3;
    int titleExtra=card?9*(titleScale-unit)+5*unit:0;
    height=(static_cast<int>(lines.size())*spacing+2*inset)*unit+titleExtra+3*unit;
    std::vector<unsigned char> pixels(static_cast<size_t>(width)*height*4);
    for(size_t i=0;i<pixels.size();i+=4) {
        pixels[i]=22; pixels[i+1]=38; pixels[i+2]=47; pixels[i+3]=255;
    }
    auto strip=[&](int top,int left,int right,int thickness,unsigned char red,unsigned char green,unsigned char blue) {
        for(int y=top;y<std::min(height,top+thickness);++y)
            for(int x=left;x<std::min(right,width);++x) {
                size_t i=4*(size_t(height-1-y)*width+x);
                pixels[i]=red; pixels[i+1]=green; pixels[i+2]=blue;
            }
    };
    const bool warning=play.assembling() && play.remaining<=20;
    strip(0,0,width,2*unit,warning?248:48,warning?124:190,warning?84:174);
    if(card) strip(inset*unit+7*titleScale+3*unit,margin,width-margin,unit,60,90,95);
    if(play.assembling()) {
        int segment=std::max(1,(width-2*margin)/6);
        for(int i=0;i<6;++i)
            strip(height-3*unit,margin+i*segment,margin+(i+1)*segment-2,2*unit,
                  i<game.placed?73:50,i<game.placed?206:72,i<game.placed?170:80);
    }
    if(card && lines.size()>1) {
        int actionTop=inset*unit+static_cast<int>(lines.size()-1)*spacing*unit+titleExtra;
        strip(actionTop-3*unit,0,width,13*unit,32,62,70);
        strip(actionTop-3*unit,0,3*unit,13*unit,240,179,72);
    }
    for(size_t row=0;row<lines.size();++row) {
        int font=row==0?titleScale:unit;
        int lineTop=inset*unit+static_cast<int>(row)*spacing*unit+(row?titleExtra:0);
        int x=margin;
        for(char c:lines[row]) {
            const unsigned char* bits=glyph(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
            for(int col=0;col<5*font && x+col<width;++col) for(int y=0;y<7*font;++y) {
                if(!(bits[col/font] & (1<<(y/font)))) continue;
                size_t i=4*(size_t(height-1-lineTop-y)*width+x+col);
                pixels[i]=row==0?255:197; pixels[i+1]=row==0?(warning?136:214):225; pixels[i+2]=row==0?115:224;
            }
            x+=6*font;
        }
    }
    if(!texture) glGenTextures(1,&texture);
    glBindTexture(GL_TEXTURE_2D,texture);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    return height;
}
void Hud::draw(const Renderer& renderer,int width,int windowHeight) const {
    glDisable(GL_DEPTH_TEST);
    glViewport(card?(width-previousWidth)/2:0,card?std::max(0,(windowHeight-height)/2):0,previousWidth,std::min(height,windowHeight));
    renderer.overlay(texture);
    glViewport(0,0,width,windowHeight);
    glEnable(GL_DEPTH_TEST);
}

#pragma endregion

#pragma region Graphics probe and assembly tests
// Graphics probe and assembly tests

namespace {
struct ProbeBuffers {
    GLuint vao{}, vbo{}, ebo{}, texture{};
    ~ProbeBuffers() {
        glDeleteTextures(1,&texture);
        gl::DeleteVertexArrays(1,&vao);
        gl::DeleteBuffers(1,&ebo);
        gl::DeleteBuffers(1,&vbo);
    }
};
}
int runCoreProbe(GLuint program, const char* capture) {
    gl::UseProgram(program);
    ProbeBuffers buffers;
    auto& [vao,vbo,ebo,tex]=buffers;
    gl::GenVertexArrays(1,&vao);
    gl::BindVertexArray(vao);
    gl::GenBuffers(1,&vbo);
    gl::BindBuffer(gl::arrayBuffer,vbo);
    const float points[] = {-1,-1,0, 0,0,1,  1,-1,0, 0,0,1,  0,1,0, 0,0,1};
    gl::BufferData(gl::arrayBuffer,sizeof(points),points,gl::staticDraw);
    gl::EnableVertexAttribArray(0);
    gl::VertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,6*sizeof(float),nullptr);
    gl::EnableVertexAttribArray(1);
    gl::VertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,6*sizeof(float),reinterpret_cast<void*>(3*sizeof(float)));
    gl::GenBuffers(1,&ebo);
    gl::BindBuffer(gl::elementBuffer,ebo);
    const unsigned indices[] = {0,1,2};
    gl::BufferData(gl::elementBuffer,sizeof(indices),indices,gl::staticDraw);
    if (!checkGL("VAO, VBO and EBO")) return 3;
    const float identity[]={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    const char* names[]={"model","view","projection"};
    for(auto name:names) gl::UniformMatrix4fv(gl::GetUniformLocation(program,name),1,GL_FALSE,identity);
    gl::Uniform3f(gl::GetUniformLocation(program,"color"),1,0,0);
    gl::Uniform3f(gl::GetUniformLocation(program,"eye"),0,0,5);
    gl::Uniform1f(gl::GetUniformLocation(program,"gloss"),8);
    glGenTextures(1,&tex);
    glBindTexture(GL_TEXTURE_2D,tex);
    const unsigned char white[]={255,255,255,255};
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA,1,1,0,GL_RGBA,GL_UNSIGNED_BYTE,white);
    gl::GenerateMipmap(GL_TEXTURE_2D);
    if (!checkGL("uniforms and texture upload")) return 3;
    glEnable(GL_DEPTH_TEST);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES,3,GL_UNSIGNED_INT,nullptr);
    if (!checkGL("clear and indexed draw")) return 3;
    // A farther green triangle must lose the depth test against the red one.
    float farther[16];
    std::copy_n(identity,16,farther);
    farther[14]=0.5f;
    gl::UniformMatrix4fv(gl::GetUniformLocation(program,"model"),1,GL_FALSE,farther);
    gl::Uniform3f(gl::GetUniformLocation(program,"color"),0,1,0);
    glDrawElements(GL_TRIANGLES,3,GL_UNSIGNED_INT,nullptr);
    if (!checkGL("occluded draw")) return 3;
    unsigned char pixel[4]{};
    float depth{};
    glReadPixels(160,120,1,1,GL_RGBA,GL_UNSIGNED_BYTE,pixel);
    if (!checkGL("color readback")) return 3;
    glReadPixels(160,120,1,1,GL_DEPTH_COMPONENT,GL_FLOAT,&depth);
    auto error=glGetError();
    std::printf("Center RGB %u %u %u, depth %.4f, GL error %u\n",pixel[0],pixel[1],pixel[2],depth,error);
    if (capture && !saveFrame(capture, 320, 240)) return 4;
    return !(pixel[0]>50 && pixel[1]==0 && std::abs(depth-0.5f)<0.001f && error==0);
}

bool verifyAssemblyRules(Toy toy);

bool verifyAssemblyRules(Toy toy) {
    Assembly g(toy);
    // Exercise the same movement commands used by the GLUT keyboard callback.
    g.select(0);
    Pose start=g.parts[0].current;
    const char* pairs[]={"da","eq","sw","ik","jl","uo"};
    for(int axis=0;axis<6;++axis) {
        g.adjust(pairs[axis][0]);
        Fit moved=g.fit(0);
        const Pose& p=g.parts[0].current;
        float delta[]={p.position.x-start.position.x,p.position.y-start.position.y,p.position.z-start.position.z,
                       p.degrees.x-start.degrees.x,p.degrees.y-start.degrees.y,p.degrees.z-start.degrees.z};
        if(std::abs(delta[axis]-(axis<3?0.1f:10.f))>0.001f || moved.distance<1) return false;
        g.adjust(pairs[axis][1]);
    }
    g.fine=true;
    g.adjust('d');
    if(std::abs(g.parts[0].current.position.x-start.position.x-0.025f)>0.001f) return false;

    for(int i=0;i<static_cast<int>(g.parts.size());++i) {
        Part& p=g.parts[i];
        g.select(i);
        Mat4 goal=g.targetMatrix(i);
        // Fixtures start near the socket. A real movement command crosses the snap threshold.
        Vec3 target{goal.m[12],goal.m[13],goal.m[14]};
        p.current={target,{0,0,g.angleTolerance+1.f}};
        if(g.trySnap()) return false;
        p.current.degrees.z=g.angleTolerance-1.f;
        if(g.fit(i).angle>g.angleTolerance) return false;
        p.current={target,{0,0,85}};
        if(g.trySnap() || g.placed!=i) return false;
        p.current.position.x+=g.positionTolerance+0.015f;
        p.current.degrees={180,180,180}; // Equivalent to identity for Rz * Ry * Rx.
        if(p.kind==PartKind::Wheel) p.current.degrees={37,180,0};
        if(p.kind==PartKind::Arm) p.current.degrees={0,90,0};
        if(g.trySnap() || g.fit(i).angle>0.1f) return false;
        if(!g.adjust('a') || !p.locked || g.selected!=-1 || g.placed!=i+1) return false;
        g.select(i);
        if(g.selected!=-1 || g.adjust('w') || g.trySnap() || g.placed!=i+1) return false;
        if(dot(p.current.position-p.target.position,p.current.position-p.target.position)>0.00001f) return false;
    }
    if(g.placed!=static_cast<int>(g.parts.size())) return false;
    g=Assembly(toy);
    if(g.placed || g.selected!=-1) return false;
    for(const auto& p:g.parts) if(p.locked) return false;
    // Assemble from the original scattered layout using only public input steps.
    for(int i=0;i<static_cast<int>(g.parts.size());++i) {
        g.select(i);
        for(int n=0;n<180 && g.selected==i;++n) {
            const Fit f=g.fit(i);
            const Vec3 a=g.parts[i].current.degrees;
            if(std::abs(a.z)>5) g.adjust(a.z>0?'o':'u');
            else if(std::abs(a.y)>5) g.adjust(a.y>0?'l':'j');
            else if(std::abs(f.offset.x)>0.05f) g.adjust(f.offset.x>0?'d':'a');
            else if(std::abs(f.offset.y)>0.05f) g.adjust(f.offset.y>0?'e':'q');
            else if(std::abs(f.offset.z)>0.05f) g.adjust(f.offset.z>0?'s':'w');
            else break;
        }
        if(!g.parts[i].locked || g.placed!=i+1) return false;
    }
    std::puts("PASS: six parts assembled from starting poses by input steps");
    std::puts("PASS: axes, fine mode, rejection, symmetry, snap, lock, completion and reset");
    return true;
}

#pragma endregion

#pragma region FreeGLUT callbacks, gameplay validation and entry point
// FreeGLUT callbacks, gameplay validation and entry point

int runCoreProbe(GLuint program,const char* capture);
namespace {
Renderer renderer;
OrbitCamera camera;
Game play;
Assembly& game() { return play.assembly; }
using Clock=std::chrono::steady_clock;
Clock::time_point lastTick;
Hud hud;
bool dragging=false, failed=false, validation=false, ready=false;
int hudHeight=0;
bool held[128]{};
WNDPROC originalWindowProc=nullptr;
void clearInput() {
    std::fill(std::begin(held),std::end(held),false);
    dragging=false;
}
LRESULT CALLBACK focusProc(HWND window,UINT message,WPARAM w,LPARAM l) {
    if(message==WM_KILLFOCUS || message==WM_CANCELMODE) clearInput();
    return CallWindowProc(originalWindowProc,window,message,w,l);
}
int width=1280, height=720;

int lastX{},lastY{},stage{};
const char* capturePrefix=nullptr;

void closeScene() {
    if(ready) {
        std::puts("Closing workshop graphics resources");
        hud.close();
        renderer.close();
        ready=false;
        if(!checkGL("release GPU resources")) failed=true;
    }
}
void reshape(int w,int h) {
    width=std::max(1,w);
    height=std::max(1,h);
    glViewport(0,0,width,height);
    glutPostRedisplay();
}
void advanceHeld(double seconds) {
    if(!play.assembling() || game().selected<0) { clearInput(); return; }
    // Both modes sustain twelve tap increments per second.
    for(unsigned char code=0;code<128 && game().selected>=0;++code)
        if(held[code]) play.adjust(code,static_cast<float>(seconds*12));
    if(game().selected<0) clearInput();
}
void syncClock() {
    auto now=Clock::now();
    if(!validation) {
        Screen before=play.screen;
        double displayed=std::ceil(play.remaining);
        double dt=std::chrono::duration<double>(now-lastTick).count();
        bool active=std::any_of(std::begin(held),std::end(held),[](bool down){return down;});
        bool flashing=game().flashSeconds>0;
        play.advance(dt);
        if(active) advanceHeld(dt);
        if(active || flashing) glutPostRedisplay();
        if(before!=play.screen || displayed!=std::ceil(play.remaining)) glutPostRedisplay();
    }
    lastTick=now;
}
void heartbeat(int) {
    syncClock();
    if(play.screen==Screen::Celebration || play.screen==Screen::Track) glutPostRedisplay();
    glutTimerFunc(16,heartbeat,0);
}
void scene(bool picking) {
    Screen view=play.visibleScene();
    if(view==Screen::Track || view==Screen::Results) {
        Vec3 eye{3.0f,4.5f,5.8f};
        renderer.begin(lookAt(eye,{0,0.25f,0}),perspective(float(width)/height),eye);
        drawTrack(renderer,game(),static_cast<float>(play.showTime));
        return;
    }
    if(view==Screen::Celebration || view==Screen::Transition) {
        Vec3 eye{1.4f,3.9f,5.7f};
        renderer.begin(lookAt(eye,{0,2.8f,0}),perspective(float(width)/height),eye);
        drawWorkshop(renderer,game(),false,static_cast<float>(play.showTime));
        return;
    }
    Vec3 eye=camera.eye();
    renderer.begin(lookAt(eye,camera.target),perspective(float(width)/height),eye,picking);
    drawWorkshop(renderer,game(),picking);
}
// The unswapped back buffer is scratch space. The normal display callback fully redraws it.
void pick(int x,int y) {
    clearInput();
    unsigned char pixel[4]{};
    if(x>=0 && x<width && y>=0 && y<height-hudHeight) {
        scene(true);
        glReadPixels(x,height-1-y,1,1,GL_RGBA,GL_UNSIGNED_BYTE,pixel);
        if(!checkGL("pick readback")) failed=true;
    }
    game().select(int(pixel[0])-1);
    glutPostRedisplay();
}
void mouse(int button,int state,int x,int y) {
    syncClock();
    if(!play.assembling()) return;
    if(button==GLUT_LEFT_BUTTON && state==GLUT_DOWN) { pick(x,y); return; }
    if(button!=GLUT_RIGHT_BUTTON) return;
    dragging=state==GLUT_DOWN;
    lastX=x;
    lastY=y;
}
void motion(int x,int y) {
    if(!play.assembling() || !dragging) return;
    camera.drag(x-lastX,y-lastY);
    lastX=x;
    lastY=y;
    glutPostRedisplay();
}
void wheel(int,int direction,int,int) {
    if(!play.assembling()) return;
    camera.zoom(direction);
    glutPostRedisplay();
}
void keyUp(unsigned char code,int,int) {
    syncClock();
    int index=std::tolower(code);
    if(index<128) held[index]=false;
}
void key(unsigned char code,int,int) {
    if(code==27) { glutLeaveMainLoop(); return; }
    code=static_cast<unsigned char>(std::tolower(code));
    syncClock();
    Screen before=play.screen;
    if(code=='p' || code==8 || code==13 || code=='m') clearInput();
    if(code=='p') play.pause();
    else if(code==13) play.enter();
    else if(code=='h' && before==Screen::Menu) play.screen=Screen::Instructions;
    else if(code=='m' && (before==Screen::Paused || before==Screen::Over || before==Screen::Results)) play=Game{};
    else if(code==8 && play.assembling()) { play.startLevel(game().toy); camera={}; }
    if(before!=play.screen) {
        dragging=false;
        if(code!='p') camera={};
        glutPostRedisplay();
        return;
    }
    if(!play.assembling()) return;
    if(code=='r') camera={};
    if(code=='f') game().fine=!game().fine;
    if(code<128 && !held[code] && play.adjust(code) && game().selected>=0) held[code]=true;
    glutPostRedisplay();
}
bool verifyVisiblePicks() {
    scene(true);
    std::vector<unsigned char> rgba(size_t(width)*height*4);
    glReadPixels(0,0,width,height,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
    for(int i=0;i<static_cast<int>(game().parts.size());++i) {
        bool found=false;
        for(int y=hudHeight;y<height && !found;++y) for(int x=0;x<width;++x) {
            if(rgba[4*(size_t(y)*width+x)]!=i+1) continue;
            mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,x,height-1-y);
            if(game().selected!=i) return false;
            found=true;
            break;
        }
        if(!found) { std::fprintf(stderr,"Part not visible: %d\n",i); return false; }
    }
    mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,0,0);
    if(game().selected!=-1) return false;
    std::puts("PASS: each visible ID and background clicked");
    return checkGL("picking checks");
}

bool verifyOcclusion() {
    // Place identical wheels on the center ray and reverse their draw order.
    Assembly saved=game();
    Vec3 forward=unit(camera.target-camera.eye());
    Vec3 back=camera.target-Vec3{0,1.90f,0};
    game().parts[2].current.position=back-Vec3{forward.x*0.9f,forward.y*0.9f,forward.z*0.9f};
    game().parts[3].current.position=back;
    mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,width/2,height/2);
    bool ok=game().selected==2;
    std::swap(game().parts[2].current,game().parts[3].current);
    mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,width/2,height/2);
    ok=ok && game().selected==3;
    game()=saved;
    return ok;
}
// Validation uses normal movement commands from each authored starting pose.
bool solvePart(int i) {
    game().select(i);
    for(int n=0;n<200 && game().selected==i;++n) {
        const Vec3 angle=game().parts[i].current.degrees;
        const Vec3 offset=game().fit(i).offset;
        unsigned char input=0;
        if(std::abs(angle.z)>5) input=angle.z>0?'o':'u';
        else if(std::abs(angle.y)>5) input=angle.y>0?'l':'j';
        else if(std::abs(offset.x)>0.05f) input=offset.x>0?'d':'a';
        else if(std::abs(offset.y)>0.05f) input=offset.y>0?'e':'q';
        else if(std::abs(offset.z)>0.05f) input=offset.z>0?'s':'w';
        else return false;
        key(input,0,0);
        keyUp(input,0,0);
    }
    return game().parts[i].locked;
}
void expect(bool result,const char* name) {
    if(!result) { std::fprintf(stderr,"FAIL: %s\n",name); failed=true; }
}
// Moving an immutable leaf socket in a temporary fixture should change only its ghost.
bool verifyGhost(int index) {
    Part& part=game().parts[index];
    // Crop to the assembly mat in the default view. The pedestal reference
    // also follows the fixture's target and sits outside this region.
    auto center=[](bool picking) {
        scene(picking);
        int x=width*2/5, y=height/3;
        int w=width*3/5-x, h=height*3/4-y;
        std::vector<unsigned char> rgba(size_t(w)*h*4);
        glReadPixels(x,y,w,h,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
        return rgba;
    };
    auto visible=center(false), ids=center(true);
    Pose original=part.target;
    part.target.position.y+=0.40f;
    bool changed=center(false)!=visible, stableIds=center(true)==ids;
    part.target=original;
    return changed!=part.locked && stableIds && checkGL("blueprint comparison");
}
void captureCurrent(const char* name) {
    if(!capturePrefix) return;
    scene(false);
    hudHeight=hud.update(play,width,height);
    hud.draw(renderer,width,height);
    std::string path=std::string(capturePrefix)+name+".ppm";
    expect(saveFrame(path.c_str(),width,height),"additional assembly capture");
}
void verifyHeldControls() {
    game().select(0);
    Pose start=game().parts[0].current;
    key('d',0,0); key('j',0,0);
    advanceHeld(0.1); advanceHeld(0.15);
    keyUp('d',0,0); advanceHeld(0.25); keyUp('j',0,0);
    Pose p=game().parts[0].current;
    expect(std::abs(p.position.x-start.position.x-0.4f)<0.001f &&
           std::abs(p.degrees.y-start.degrees.y-70.f)<0.001f,"elapsed movement, rotation and independent release");
    key('f',0,0); key('e',0,0); advanceHeld(0.25);
    SendMessage(WindowFromDC(wglGetCurrentDC()),WM_CANCELMODE,0,0);
    advanceHeld(0.5);
    expect(std::abs(game().parts[0].current.position.y-start.position.y-0.1f)<0.001f,"fine hold and cancelled input");
    key('a',0,0); key('p',0,0); key('p',0,0);
    p=game().parts[0].current;
    advanceHeld(0.2);
    expect(game().parts[0].current.position.x==p.position.x,"pause clears input");
    key('o',0,0);
    SendMessage(WindowFromDC(wglGetCurrentDC()),WM_KILLFOCUS,0,0);
    p=game().parts[0].current;
    advanceHeld(0.25);
    expect(game().parts[0].current.degrees.z==p.degrees.z,"focus loss clears rotation");
    key(8,0,0);
}
void validateFlow() {
    const auto award=[](LevelRules rules,double elapsed) {
        return 6*rules.points+pointsPerSecond*static_cast<int>(std::floor(rules.seconds-elapsed));
    };
    const int robotAward=award(robotRules,10.25), carAward=award(carRules,12.75);
    switch(stage) {
    case 0:
        expect(play.screen==Screen::Menu,"main menu");
        key('h',0,0);
        break;
    case 1:
        expect(play.screen==Screen::Instructions,"instructions");
        key(13,0,0); key(13,0,0);
        expect(play.screen==Screen::Robot && play.remaining==robotRules.seconds,"start");
        key('\t',0,0);
        expect(play.screen==Screen::Robot,"no level skip");
        play.advance(10);
        expect(solvePart(0) && play.score()==100,"robot part points");
        key('p',0,0);
        break;
    case 2:
        play.advance(99);
        key('d',0,0);
        expect(play.screen==Screen::Paused && play.remaining==robotRules.seconds-10 && play.score()==100,"pause");
        key('p',0,0); key(8,0,0);
        expect(play.remaining==robotRules.seconds && play.score()==0 && game().placed==0,"robot restart");
        play.advance(robotRules.seconds+1);
        break;
    case 3:
        expect(play.screen==Screen::Over && play.remaining==0,"robot timeout");
        key(13,0,0);
        break;
    case 4:
        expect(verifyAssemblyRules(Toy::Robot) && verifyAssemblyRules(Toy::Car),"assembly regression");
        expect(verifyGhost(1),"loose robot head ghost visible and absent from picking");
        verifyHeldControls();
        expect(verifyVisiblePicks(),"robot picking");
        mouse(GLUT_RIGHT_BUTTON,GLUT_DOWN,100,100); motion(150,122);
        mouse(GLUT_RIGHT_BUTTON,GLUT_UP,150,122); wheel(0,1,0,0);
        game().select(1);
        glutReshapeWindow(800,800);
        break;
    case 5:
        if(width!=800 || height!=800) return;
        expect(camera.yaw!=OrbitCamera{}.yaw && camera.distance<OrbitCamera{}.distance && verifyVisiblePicks(),"orbit zoom resize picking");
        play.advance(10.25);
        game().select(0);
        while(game().fit(0).offset.x>0.30f) { key('d',0,0); keyUp('d',0,0); }
        captureCurrent("near");
        expect(solvePart(0),"torso placement");
        captureCurrent("installed");
        for(int i=1;i<6;++i) expect(solvePart(i),"robot assembly");
        expect(play.screen==Screen::Celebration && play.score()==robotAward && play.bonus==robotAward-6*robotRules.points,"robot award");
        play.advance(0.25);
        break;
    case 6:
        for(const Part& p:game().parts) {
            if(p.parent<0) continue;
            Mat4 rest=p.current.matrix(), animated=rest*robotJoint(p,0.25f);
            expect(rest.m[12]==animated.m[12] && rest.m[13]==animated.m[13] && rest.m[14]==animated.m[14],
                   "rotation preserves attachment pivot");
        }
        key('p',0,0); play.advance(4); key('p',0,0);
        expect(play.showTime==0.25 && play.remaining==robotRules.seconds-10.25,"dance pause");
        expect(!play.adjust('a') && play.score()==robotAward,"no repeated award");
        play.advance(0.50);
        break;
    case 7: play.advance(4); break;
    case 8:
        expect(play.screen==Screen::Transition && play.score()==robotAward,"intermission");
        key(13,0,0);
        expect(play.screen==Screen::Car && play.remaining==carRules.seconds && play.bank==robotAward,"car start");
        expect(game().positionTolerance==0.35f && game().angleTolerance==25,"car difficulty");
        expect(verifyGhost(1),"loose car cabin ghost visible and absent from picking");
        expect(verifyVisiblePicks() && verifyOcclusion(),"car picking and nearest wheel");
        expect(solvePart(0) && play.score()==robotAward+carRules.points,"car placement points");
        expect(solvePart(1) && verifyGhost(1),"locked cabin ghost removed");
        play.advance(carRules.seconds); key(13,0,0);
        expect(play.screen==Screen::Car && play.score()==robotAward && game().placed==0,"car retry checkpoint");
        break;
    case 9:
        play.advance(12.75);
        for(int i=0;i<6;++i) expect(solvePart(i),"car assembly");
        expect(play.screen==Screen::Track && play.score()==robotAward+carAward && play.bonus==carAward-6*carRules.points,"car award");
        play.advance(0.6);
        break;
    case 10: {
        Mat4 start=carPath(0), quarter=carPath(static_cast<float>(lapSeconds)/4);
        expect(start.m[12]>2 && std::abs(start.m[14])<0.001f && quarter.m[14]>2 &&
               std::abs(quarter.m[12])<0.001f && quarter.m[8]<-0.7f,"quarter lap position and tangent");
        float outer=wheelAngle(1,0.56f), inner=wheelAngle(1,-0.56f);
        expect(outer>inner && inner>0 && std::abs(wheelAngle(2,0.56f)-2*outer)<0.001f,"wheel rolling distance");
        key('p',0,0); play.advance(20); key('p',0,0);
        expect(play.showTime==0.6 && play.remaining==carRules.seconds-12.75,"track pause");
        play.advance(2);
        break;
    }
    case 11: play.advance(lapSeconds); break;
    case 12:
        expect(play.screen==Screen::Results && play.score()==robotAward+carAward,"final results");
        key(13,0,0);
        expect(play.screen==Screen::Robot && play.score()==0 && play.remaining==robotRules.seconds,"replay");
        play.advance(robotRules.seconds-19);
        game().select(0);
        glutReshapeWindow(640,480);
        break;
    case 13:
        if(width!=640 || height!=480) return;
        expect(play.remaining==19,"low time");
        play.advance(-5);
        expect(play.remaining==19,"negative elapsed time");
        key(255,0,0);
        mouse(GLUT_LEFT_BUTTON,GLUT_DOWN,-1,-1);
        expect(game().selected==-1 && play.score()==0,"invalid input and offscreen click");
        key(27,0,0);
        break;
    }
    ++stage;
    glutPostRedisplay();
}
void display() {
    scene(false);
    hudHeight=hud.update(play,width,height);
    hud.draw(renderer,width,height);
    if(!checkGL("workshop draw")) failed=true;
    if(!validation) glutSwapBuffers();
    if(validation) {
        GLint viewport[4]{};
        glGetIntegerv(GL_VIEWPORT,viewport);
        float depth=1;
        glReadPixels(width/2,height/2,1,1,GL_DEPTH_COMPONENT,GL_FLOAT,&depth);
        if(!checkGL("depth readback") || !(depth>0 && depth<1) || !glIsEnabled(GL_DEPTH_TEST)) failed=true;
        std::printf("Stage %d: viewport %dx%d, yaw %.1f, radius %.2f, center depth %.5f\n",
                    stage,viewport[2],viewport[3],camera.yaw,camera.distance,depth);
        if(capturePrefix) {
            std::string path=std::string(capturePrefix)+std::to_string(stage)+".ppm";
            if(!saveFrame(path.c_str(),width,height)) failed=true;
        }
        validateFlow();
    }
    if(!checkGL("swap buffers")) failed=true;
    if(failed) glutLeaveMainLoop();
}
void timeout(int) {
    if(stage<14) { failed=true; glutLeaveMainLoop(); }
}
}

int main(int argc,char** argv) {
    bool probe=argc>1 && std::strcmp(argv[1],"--probe")==0;
    validation=argc>1 && std::strcmp(argv[1],"--validate")==0;
    if(argc>2) capturePrefix=argv[2];
    glutInit(&argc,argv);
    glutInitContextVersion(3,3);
    glutInitContextProfile(GLUT_CORE_PROFILE);
    glutSetOption(GLUT_MULTISAMPLE,4);
    glutInitDisplayMode(GLUT_DOUBLE|GLUT_DEPTH|GLUT_RGBA|GLUT_MULTISAMPLE);
    glutInitWindowSize(probe?320:width,probe?240:height);
    int window=glutCreateWindow("ToyCraft 3D");
    if(!checkGL("glutCreateWindow") || !gl::initialize() || !checkGL("context queries and function loading")) return 1;
    GLint samples=0;
    glGetIntegerv(0x80A9,&samples); // GL_SAMPLES for the active default framebuffer
    std::printf("Framebuffer samples: %d\n",samples);
    if(probe) {
        GLuint program=buildWorkshopProgram();
        if(!program || !checkGL("compile and link shaders")) return 2;
        int result=runCoreProbe(program,capturePrefix);
        gl::UseProgram(0);
        gl::DeleteProgram(program);
        if(!checkGL("probe cleanup")) result=1;
        glutDestroyWindow(window);
        return result;
    }
    if(!renderer.initialize()) {
        renderer.close();
        glutDestroyWindow(window);
        return 1;
    }
    ready=true;
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE,GLUT_ACTION_GLUTMAINLOOP_RETURNS);
    glutCloseFunc(closeScene);
    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutMouseWheelFunc(wheel);
    glutKeyboardFunc(key);
    glutKeyboardUpFunc(keyUp);
    glutIgnoreKeyRepeat(1);
    // FreeGLUT entry callbacks report pointer crossings, not keyboard focus.
    HWND nativeWindow=WindowFromDC(wglGetCurrentDC());
    originalWindowProc=reinterpret_cast<WNDPROC>(SetWindowLongPtr(nativeWindow,GWLP_WNDPROC,reinterpret_cast<LONG_PTR>(focusProc)));
    if(!originalWindowProc) { std::fprintf(stderr,"Cannot monitor keyboard focus\n"); return 1; }
    glDisable(GL_DITHER); // IDs must survive an eight-bit color readback unchanged.
    std::puts("Enter starts the challenge. H opens instructions. P pauses or resumes.");
    lastTick=Clock::now();
    if(validation) glutTimerFunc(20000,timeout,0);
    else glutTimerFunc(16,heartbeat,0);
    glutMainLoop();
    return failed || (validation && (stage!=14 || ready)) ? 1 : 0;
}

#pragma endregion
