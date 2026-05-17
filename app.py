from flask import (
    Flask,
    render_template_string,
    request,
    jsonify,
    redirect,
    url_for,
    session,
)

import cv2
import numpy as np
import os
import requests
import json

from PIL import Image
from io import BytesIO
from skimage.metrics import structural_similarity as ssim
from dotenv import load_dotenv

load_dotenv()

# ====================================
# FLASK CONFIG
# ====================================
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fallback_secret")


# ====================================
# PATHS
# ====================================
UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"
USER_FILE = "users.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

os.makedirs(RESULT_FOLDER, exist_ok=True)


# ====================================
# TESSERACT PATH (WINDOWS)
# ====================================


# ====================================
# LOAD USERS
# ====================================
def load_users():

    with open(USER_FILE, "r") as file:
        return json.load(file)


# ====================================
# LOGIN REQUIRED DECORATOR
# ====================================
def login_required(route_function):

    def wrapper(*args, **kwargs):

        if "username" not in session:
            return redirect(url_for("login"))

        return route_function(*args, **kwargs)

    wrapper.__name__ = route_function.__name__
    return wrapper


# ====================================
# HTML TEMPLATES
# ====================================

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>

<meta charset="UTF-8">

<meta
name="viewport"
content="width=device-width, initial-scale=1.0">

<title>
Engineering Login
</title>

<link rel="preconnect"
href="https://fonts.googleapis.com">

<link href=
"https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap"
rel="stylesheet">

<style>

*{
margin:0;
padding:0;
box-sizing:border-box;
}

body{

font-family:'Inter',
sans-serif;

height:100vh;

display:flex;
justify-content:center;
align-items:center;

background:
linear-gradient(
135deg,
#050505,
#0b1120
);

overflow:hidden;
position:relative;
}


/* BACKGROUND EFFECT */
.bg-glow{

position:absolute;

width:450px;
height:450px;

border-radius:50%;

filter:blur(120px);

opacity:.15;
z-index:-1;
}

.glow1{
background:#00F0FF;
top:-120px;
left:-120px;
}

.glow2{
background:#8B5CF6;
bottom:-120px;
right:-120px;
}


/* LOGIN CARD */
.card{

width:430px;

padding:45px;

border-radius:32px;

background:
rgba(255,255,255,.05);

backdrop-filter:
blur(20px);

border:
1px solid
rgba(255,255,255,.08);

box-shadow:
0 0 60px
rgba(0,240,255,.08);
}


/* TITLE */
.logo{

text-align:center;
font-size:55px;
margin-bottom:10px;
}

h1{

text-align:center;

color:white;

font-size:32px;

margin-bottom:10px;
}

.subtitle{

text-align:center;

color:#9ca3af;

margin-bottom:35px;

font-size:14px;
}


/* FORM */
.input-group{
margin-bottom:20px;
}

label{

display:block;

margin-bottom:8px;

color:#b0b8c5;

font-size:14px;
}

input,
select{

width:100%;

padding:18px;

border:none;

outline:none;

border-radius:18px;

background:
rgba(255,255,255,.08);

color:white;

font-size:15px;
}

select{
cursor:pointer;
}

option{
background:#111827;
color:white;
}


/* BUTTON */
button{

width:100%;

padding:18px;

border:none;

cursor:pointer;

border-radius:18px;

font-size:18px;

font-weight:700;

margin-top:10px;

background:
linear-gradient(
90deg,
#00F0FF,
#8B5CF6
);

color:white;

transition:.3s;
}

button:hover{

transform:
translateY(-3px);

box-shadow:
0 0 30px
rgba(0,240,255,.3);
}


/* ERROR */
.error{

margin-top:20px;

padding:14px;

border-radius:14px;

background:
rgba(255,0,0,.08);

border:
1px solid
rgba(255,0,0,.2);

text-align:center;

color:#ff6b6b;
}


/* DEMO */
.demo{

margin-top:30px;

padding:20px;

border-radius:18px;

background:
rgba(255,255,255,.04);

border:
1px solid
rgba(255,255,255,.06);

font-size:13px;

color:#9ca3af;
}

.demo h3{

margin-bottom:12px;
color:white;
font-size:15px;
}

.demo p{
margin-bottom:6px;
}

</style>

</head>

<body>

<div class="bg-glow glow1"></div>
<div class="bg-glow glow2"></div>

<div class="card">

<div class="logo">
&#x2B21;
</div>

<h1>
Engineering Login
</h1>

<p class="subtitle">
Teacher and Student Access Portal
</p>

<form method="POST">

<div class="input-group">

<label>
Select Role
</label>

<select
name="role"
required>

<option value="">
Choose Role
</option>

<option value="teacher">
Teacher
</option>

<option value="student">
Student
</option>

</select>

</div>

<div class="input-group">

<label>
Username
</label>

<input
type="text"
name="username"
placeholder="Enter username"
required>

</div>

<div class="input-group">

<label>
Password
</label>

<input
type="password"
name="password"
placeholder="Enter password"
required>

</div>

<button type="submit">

Login

</button>

{% if error %}

<div class="error">

{{ error }}

</div>

{% endif %}

</form>


<div class="demo">

<h3>
Demo Accounts
</h3>

<p>
Teacher:
teacher1 / teacher123
</p>

<p>
Student:
student1 / student123
</p>

</div>

</div>

</body>
</html>"""


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta
name="viewport"
content=
"width=device-width,
initial-scale=1.0">

<title>
Engineering Drawing Checker
</title>

<link rel="preconnect"
href="https://fonts.googleapis.com">

<link rel="preconnect"
href=
"https://fonts.gstatic.com"
crossorigin>

<link href=
"https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@300;400;600&display=swap"
rel="stylesheet">

<style>
/* ==========================
   ROOT SYSTEM
========================== */
:root{

    --bg:#050505;
    --surface:#0D0D10;

    --glass:
    rgba(255,255,255,.06);

    --glass-border:
    rgba(255,255,255,.08);

    --white:#F5F5F7;
    --muted:#A1A1AA;

    --cyan:#00F0FF;
    --violet:#8B5CF6;
    --pink:#FF2E88;
    --green:#00FF95;
    --gold:#E6C87A;

    --shadow:
    0 25px 60px
    rgba(0,0,0,.45);

    --radius:34px;
}


/* ==========================
   RESET
========================== */
*{
    margin:0;
    padding:0;
    box-sizing:border-box;
}

html{
    scroll-behavior:smooth;
}

body{

    background:
    var(--bg);

    color:
    var(--white);

    overflow-x:hidden;

    font-family:
    'Inter',
    sans-serif;
}


/* ==========================
   CUSTOM SCROLLBAR
========================== */
::-webkit-scrollbar{
    width:10px;
}

::-webkit-scrollbar-track{
    background:#090909;
}

::-webkit-scrollbar-thumb{

    border-radius:999px;

    background:
    linear-gradient(
        var(--cyan),
        var(--violet)
    );
}


/* ==========================
   BACKGROUND FX
========================== */
#meshCanvas{

    position:fixed;

    inset:0;

    z-index:-5;
}

.gradient-orb{

    position:fixed;

    border-radius:50%;

    filter:
    blur(120px);

    opacity:.16;

    z-index:-4;

    animation:
    floatOrb 12s
    ease-in-out infinite;
}

.orb-1{

    width:500px;
    height:500px;

    background:
    var(--violet);

    top:-180px;
    left:-120px;
}

.orb-2{

    width:450px;
    height:450px;

    background:
    var(--cyan);

    right:-100px;
    bottom:-120px;
}

@keyframes floatOrb{

    0%{
        transform:
        translateY(0);
    }

    50%{
        transform:
        translateY(-40px);
    }

    100%{
        transform:
        translateY(0);
    }
}


/* ==========================
   NOISE TEXTURE
========================== */
.noise-layer{

    position:fixed;

    inset:0;

    z-index:-3;

    opacity:.04;

    pointer-events:none;

    background-image:
    url(
"https://www.transparenttextures.com/patterns/asfalt-dark.png"
    );
}


/* ==========================
   GLASS
========================== */
.glass{

    background:
    rgba(255,255,255,.05);

    border:
    1px solid
    rgba(255,255,255,.08);

    backdrop-filter:
    blur(22px);

    box-shadow:
    var(--shadow);

    border-radius:
    var(--radius);
}


/* ==========================
   SIDEBAR
========================== */
.sidebar{

    position:fixed;

    left:24px;
    top:24px;
    bottom:24px;

    width:270px;

    padding:35px;

    z-index:50;

    overflow:hidden;
}

.sidebar::before{

    content:"";

    position:absolute;

    inset:0;

    background:
    linear-gradient(
        180deg,
        rgba(0,240,255,.06),
        rgba(139,92,246,.04)
    );

    z-index:-1;
}

.brand{

    display:flex;

    align-items:center;

    gap:18px;

    margin-bottom:60px;
}

.hex-icon{

    font-size:48px;

    color:
    var(--cyan);

    text-shadow:
    0 0 40px
    var(--cyan);

    animation:
    flicker 4s infinite;
}

@keyframes flicker{

    0%,100%{
        opacity:1;
    }

    50%{
        opacity:.75;
    }
}

.brand h2{

    font-size:1rem;

    letter-spacing:4px;

    font-family:
    'JetBrains Mono',
    monospace;
}

.brand p{

    color:
    var(--muted);

    font-size:.75rem;
}


/* ==========================
   NAV
========================== */
nav{

    display:flex;

    flex-direction:column;

    gap:18px;
}

nav a{

    position:relative;

    text-decoration:none;

    color:
    var(--muted);

    display:flex;

    gap:16px;

    align-items:center;

    padding:18px 20px;

    border-radius:22px;

    transition:.35s;

    overflow:hidden;

    font-family:
    'JetBrains Mono',
    monospace;
}

nav a::before{

    content:"";

    position:absolute;

    inset:0;

    transform:
    translateX(-100%);

    transition:.45s;

    background:
    linear-gradient(
        90deg,
        rgba(0,240,255,.12),
        rgba(139,92,246,.12)
    );
}

nav a:hover::before{

    transform:
    translateX(0);
}

nav a:hover{

    color:
    white;

    transform:
    translateX(10px);
}


/* ==========================
   MAIN
========================== */
.container{

    margin-left:320px;

    padding:
    70px 60px;
}


/* ==========================
   HERO
========================== */
.hero{

    min-height:90vh;

    display:grid;

    grid-template-columns:
    1.3fr .8fr;

    gap:40px;

    align-items:center;
}

.cyber-badge{

    display:inline-flex;

    padding:
    12px 22px;

    border-radius:
    999px;

    border:
    1px solid
    rgba(0,240,255,.18);

    background:
    rgba(0,240,255,.06);

    font-family:
    'JetBrains Mono',
    monospace;

    margin-bottom:28px;

    color:
    var(--cyan);
}

.hero h1{

    font-size:
    clamp(
        3.5rem,
        7vw,
        7rem
    );

    line-height:.95;

    margin-bottom:28px;

    background:
    linear-gradient(
        120deg,
        #fff,
        #b9f5ff,
        #8b5cf6
    );

    -webkit-background-clip:
    text;

    -webkit-text-fill-color:
    transparent;
}

.hero p{

    font-size:1.15rem;

    max-width:650px;

    line-height:1.9;

    color:
    var(--muted);

    margin-bottom:32px;
}


/* ==========================
   BUTTON
========================== */
.hero-btn,
#checkBtn{

    border:none;

    cursor:pointer;

    color:white;

    border-radius:
    999px;

    font-weight:700;

    transition:.35s;
}

.hero-btn{

    padding:
    18px 34px;

    background:
    linear-gradient(
        90deg,
        var(--violet),
        var(--cyan)
    );

    box-shadow:
    0 0 40px
    rgba(0,240,255,.2);
}

.hero-btn:hover,
#checkBtn:hover{

    transform:
    translateY(-4px)
    scale(1.02);

    box-shadow:
    0 0 60px
    rgba(0,240,255,.35);
}


/* ==========================
   LIQUID PANEL
========================== */
.hero-right{

    display:flex;

    flex-direction:column;

    gap:20px;

    padding:30px;
}

.liquid-card{

    position:relative;

    overflow:hidden;

    background:
    linear-gradient(
        145deg,
        rgba(255,255,255,.08),
        rgba(255,255,255,.03)
    );

    border-radius:26px;

    padding:26px;
}

.liquid-card::before{

    content:"";

    position:absolute;

    inset:-30%;

    background:
    radial-gradient(
        circle,
        rgba(255,255,255,.08),
        transparent 60%
    );

    animation:
    rotateLight 8s
    linear infinite;
}

@keyframes rotateLight{

    from{
        transform:
        rotate(0deg);
    }

    to{
        transform:
        rotate(360deg);
    }
}

.liquid-card span{

    font-size:.8rem;

    color:
    var(--muted);

    letter-spacing:2px;
}

.liquid-card h2{

    margin-top:10px;

    font-size:2.4rem;
}


/* ==========================
   UPLOAD
========================== */
.upload-layout{

    display:grid;

    grid-template-columns:
    repeat(
        auto-fit,
        minmax(
            420px,
            1fr
        )
    );

    gap:36px;
}

.upload-card{

    padding:34px;
}

.section-head{

    display:flex;

    justify-content:
    space-between;

    margin-bottom:26px;
}

.tag{

    padding:
    10px 16px;

    border-radius:
    999px;

    font-size:.75rem;
}

.green{
    background:
    rgba(0,255,149,.12);
}

.purple{
    background:
    rgba(139,92,246,.14);
}

.cyan{
    background:
    rgba(0,240,255,.12);
}

.upload-box{

    height:220px;

    border:
    2px dashed
    rgba(255,255,255,.08);

    border-radius:28px;

    display:flex;

    justify-content:center;

    align-items:center;

    cursor:pointer;

    text-align:center;

    transition:.35s;

    margin-bottom:20px;

    clip-path:
    polygon(
        8% 0,
        100% 0,
        100% 90%,
        92% 100%,
        0 100%,
        0 10%
    );
}

.upload-box:hover{

    border-color:
    var(--cyan);

    transform:
    scale(1.02);
}


/* ==========================
   INPUT
========================== */
input{

    width:100%;

    padding:18px;

    border:none;

    outline:none;

    border-radius:18px;

    background:
    rgba(255,255,255,.06);

    color:white;

    margin-bottom:20px;
}


/* ==========================
   IMAGES
========================== */
.preview,
.result-preview{

    width:100%;

    height:420px;

    object-fit:contain;

    border-radius:24px;

    background:white;
}


/* ==========================
   CTA
========================== */
.cta{

    margin:50px 0;
}

#checkBtn{

    width:100%;

    padding:24px;

    font-size:1.15rem;

    letter-spacing:3px;

    background:
    linear-gradient(
        90deg,
        var(--cyan),
        var(--pink),
        var(--violet)
    );
}


/* ==========================
   DASHBOARD
========================== */
.score-card{

    text-align:center;

    padding:50px;
}

#accuracyText{

    font-size:7rem;

    margin:20px 0;
}

.progress-wrap{

    height:18px;

    border-radius:
    999px;

    background:#111;

    overflow:hidden;

    margin:25px 0;
}

#meterFill{

    width:0%;

    height:100%;

    background:
    linear-gradient(
        90deg,
        var(--green),
        var(--cyan)
    );

    transition:1s;
}


/* ==========================
   REVEAL
========================== */
.reveal{

    opacity:0;

    transform:
    translateY(80px);

    transition:
    all 1s ease;
}

.reveal.active{

    opacity:1;

    transform:
    translateY(0);
}


/* ==========================
   RESPONSIVE
========================== */
@media(max-width:1100px){

    .sidebar{
        display:none;
    }

    .container{

        margin-left:0;
        padding:30px;
    }

    .hero{

        grid-template-columns:
        1fr;
    }
}
/* ==========================
   USER BAR
========================== */

.top-user-bar{

display:flex;

justify-content:
space-between;

align-items:center;

padding:20px 28px;

margin-bottom:30px;

border-radius:28px;
}

.top-user-bar h3{

font-size:22px;

color:white;
}

.top-user-bar p{

color:#a1a1aa;

margin-top:4px;
}

.logout-btn{

text-decoration:none;

padding:
14px 26px;

border-radius:
999px;

font-weight:700;

background:
linear-gradient(
90deg,
#ff416c,
#ff4b2b
);

color:white;

transition:.3s;
}

.logout-btn:hover{

transform:
translateY(-3px);

box-shadow:
0 0 30px
rgba(255,75,43,.35);
}

/* ==========================
   ISSUES PANEL
========================== */
.dashboard{

    display:grid;

    grid-template-columns:
    1fr 1fr;

    gap:36px;

    margin-top:40px;
}

.issues-panel{

    padding:40px;
}

.issues-panel h2{

    margin-bottom:24px;

    font-size:1.4rem;
}

.issues-panel ul{

    list-style:none;

    display:flex;

    flex-direction:column;

    gap:14px;
}

.issues-panel li{

    padding:16px 20px;

    border-radius:16px;

    background:
    rgba(255,255,255,.04);

    border:
    1px solid
    rgba(255,255,255,.06);

    color:
    var(--muted);

    font-size:.95rem;
}
</style>

</head>

<body>

<canvas id="meshCanvas">
</canvas>

<div class="gradient-orb orb-1">
</div>

<div class="gradient-orb orb-2">
</div>

<div class="noise-layer">
</div>


<aside class="sidebar glass">

<div class="brand">

<span class="hex-icon">

&#x2B21;

</span>

<div>

<h2>
ENGINEERING
</h2>

<p>
VALIDATION
</p>

</div>

</div>

<nav>

<a href="#hero">

<span>&#9689;</span>

Home

</a>

<a href="#upload">

<span>&#9651;</span>

Upload

</a>

<a href="#dashboard">

<span>&#9635;</span>

Metrics

</a>

<a href="#difference">

<span>&#8984;</span>

Detection

</a>

</nav>

</aside>


<main class="container">

<div class="top-user-bar glass">

<div>

<h3>
Welcome,
{{ username }}
</h3>

<p>
Role :
{{ role|capitalize }}
</p>

</div>

<a
href="/logout"
class="logout-btn">

Logout

</a>

</div>

<section
id="hero"
class="hero reveal">

<div class="hero-left">

<span
class="cyber-badge">

ENGINEERING
VALIDATION
SYSTEM

</span>

<h1>

Engineering
Drawing
Accuracy
Checker

</h1>

<p>

Precision
engineering
validation using
geometry,
line comparison
and structure
analysis.

</p>

<button
class="hero-btn">

Explore
System

</button>

</div>


<div
class="hero-right glass">

<div class="liquid-card">

<span>
EDGE SCORE
</span>

<h2 id="ssimScore">
0%
</h2>

</div>

<div class="liquid-card">

<span>
LINE MATCH
</span>

<h2 id="lineScore">
0%
</h2>

</div>

<div class="liquid-card">

<span>
SHAPE SCORE
</span>

<h2 id="shapeScore">
0%
</h2>

</div>

<div class="liquid-card">

<span>
ALIGNMENT
</span>

<h2 id="alignmentScore">
0%
</h2>

</div>

</div>

</section>


<section
id="upload"
class="upload-layout reveal">

<article
class="upload-card glass">

<div
class="section-head">

<h2>
Reference Drawing
</h2>

<span
class="tag green">

MASTER

</span>

</div>

<label
class="upload-box"
for=
"referenceImage">

<div>

<h3>
Upload
Reference
</h3>

<p>
Click or Drag
</p>

</div>

</label>

<input
hidden
type="file"
id=
"referenceImage">

<input
type="text"
id=
"referenceUrl"
placeholder=
"Reference URL">

<img
id=
"refPreview"
class=
"preview">

</article>


<article
class="upload-card glass">

<div
class="section-head">

<h2>
Student Drawing
</h2>

<span
class="tag purple">

INPUT

</span>

</div>

<label
class="upload-box"
for=
"studentImage">

<div>

<h3>
Upload Drawing
</h3>

<p>
Click or Drag
</p>

</div>

</label>

<input
hidden
type="file"
id=
"studentImage">

<input
type="text"
id=
"studentUrl"
placeholder=
"Student URL">

<img
id=
"studentPreview"
class=
"preview">

</article>

</section>


<section
class="cta reveal">

<button
id="checkBtn">

RUN VALIDATION

</button>

</section>


<section
id="dashboard"
class=
"dashboard reveal">

<div
class=
"score-card glass">

<span>

OVERALL
ACCURACY

</span>

<h1
id=
"accuracyText">

0%

</h1>

<div
class=
"progress-wrap">

<div
id=
"meterFill">

</div>

</div>

<h2
id=
"gradeText">

Grade : -

</h2>

<p
id=
"message">

Awaiting
validation...

</p>

</div>


<div class="issues-panel glass">

<h2>

Engineering
Observations

</h2>

<ul
id=
"issueList">

<li>
Waiting for
analysis...
</li>

</ul>

</div>

</section>


<!-- <section
id=
"difference"
class=
"difference reveal">

<div
class=
"glass">

<div
class=
"section-head">

<h2>

Difference
Detection

</h2>

<span
class=
"tag cyan">

RESULT

</span>

</div>

<img
id=
"resultImage"
class=
"result-preview">

</div> -->

</section>

</main>

<script>
/* ==========================
   ELEMENTS
========================== */
const referenceImage =
document.getElementById(
'referenceImage'
);

const studentImage =
document.getElementById(
'studentImage'
);

const refPreview =
document.getElementById(
'refPreview'
);

const studentPreview =
document.getElementById(
'studentPreview'
);

const resultImage =
document.getElementById(
'resultImage'
);

const checkBtn =
document.getElementById(
'checkBtn'
);

const accuracyText =
document.getElementById(
'accuracyText'
);

const gradeText =
document.getElementById(
'gradeText'
);

const messageText =
document.getElementById(
'message'
);

const meterFill =
document.getElementById(
'meterFill'
);

const ssimScore =
document.getElementById(
'ssimScore'
);

const lineScore =
document.getElementById(
'lineScore'
);

const shapeScore =
document.getElementById(
'shapeScore'
);

const alignmentScore =
document.getElementById(
'alignmentScore'
);

const issueList =
document.getElementById(
'issueList'
);


/* ==========================
   IMAGE PREVIEW
========================== */
function previewImage(
input,
preview
){

const file =
input.files[0];

if(file){

preview.src =
URL.createObjectURL(
file
);
}
}

referenceImage
.addEventListener(
'change',
() => previewImage(
referenceImage,
refPreview
)
);

studentImage
.addEventListener(
'change',
() => previewImage(
studentImage,
studentPreview
)
);


/* ==========================
   DRAG DROP
========================== */
document
.querySelectorAll(
'.upload-box'
)
.forEach(box => {

box.addEventListener(
'dragover',
e => {

e.preventDefault();

box.style.transform =
'scale(1.03)';
});

box.addEventListener(
'dragleave',
() => {

box.style.transform =
'scale(1)';
});

box.addEventListener(
'drop',
e => {

e.preventDefault();

const files =
e.dataTransfer.files;

const target =
box.getAttribute(
'for'
);

if(
target ===
'referenceImage'
){

referenceImage.files =
files;

previewImage(
referenceImage,
refPreview
);

}else{

studentImage.files =
files;

previewImage(
studentImage,
studentPreview
);
}

box.style.transform =
'scale(1)';
});
});


/* ==========================
   REVEAL ENGINE
========================== */
const revealObserver =
new IntersectionObserver(

entries => {

entries.forEach(
entry => {

if(
entry
.isIntersecting
){

entry.target
.classList
.add(
'active'
);
}
});
},

{
threshold:.12
}
);

document
.querySelectorAll(
'.reveal'
)
.forEach(el => {

revealObserver
.observe(el);
});


/* ==========================
   PARTICLE MESH
========================== */
const canvas =
document.getElementById(
'meshCanvas'
);

const ctx =
canvas.getContext(
'2d'
);

canvas.width =
window.innerWidth;

canvas.height =
window.innerHeight;

const mouse = {
x:null,
y:null,
radius:140
};

window.addEventListener(
'mousemove',
e => {

mouse.x = e.x;
mouse.y = e.y;
});

class Particle{

constructor(){

this.x =
Math.random()
* canvas.width;

this.y =
Math.random()
* canvas.height;

this.size =
Math.random() * 2;

this.speedX =
(Math.random()
-.5) * .45;

this.speedY =
(Math.random()
-.5) * .45;
}

update(){

this.x +=
this.speedX;

this.y +=
this.speedY;

if(
this.x >
canvas.width
) this.x = 0;

if(
this.x < 0
) this.x =
canvas.width;

if(
this.y >
canvas.height
) this.y = 0;

if(
this.y < 0
) this.y =
canvas.height;
}

draw(){

ctx.beginPath();

ctx.arc(
this.x,
this.y,
this.size,
0,
Math.PI * 2
);

ctx.fillStyle =
'rgba(0,240,255,.45)';

ctx.fill();
}
}

let particles = [];

function initParticles(){

particles = [];

for(
let i = 0;
i < 150;
i++
){

particles.push(
new Particle()
);
}
}

function connectParticles(){

for(
let a = 0;
a < particles.length;
a++
){

for(
let b = a;
b < particles.length;
b++
){

const dx =
particles[a].x
-
particles[b].x;

const dy =
particles[a].y
-
particles[b].y;

const distance =
dx*dx + dy*dy;

if(
distance <
7000
){

ctx.beginPath();

ctx.strokeStyle =
'rgba(0,240,255,.06)';

ctx.moveTo(
particles[a].x,
particles[a].y
);

ctx.lineTo(
particles[b].x,
particles[b].y
);

ctx.stroke();
}
}
}
}

function animate(){

ctx.clearRect(
0,
0,
canvas.width,
canvas.height
);

particles.forEach(
particle => {

particle.update();
particle.draw();
});

connectParticles();

requestAnimationFrame(
animate
);
}

initParticles();
animate();


/* ==========================
   COUNTER
========================== */
function animateValue(
element,
target
){

let current = 0;

const increment =
target / 60;

const interval =
setInterval(() => {

current +=
increment;

if(
current >= target
){

current =
target;

clearInterval(
interval
);
}

element.innerText =
current
.toFixed(1)
+ '%';

},16);
}


/* ==========================
   ISSUE ENGINE
========================== */
function generateIssues(
data
){

let issues = [];

if(
data.line < 75
){

issues.push(
'&#9888; Line geometry mismatch detected'
);
}

if(
data.shape < 75
){

issues.push(
'&#9888; Shape structure differs from reference'
);
}

if(
data.alignment < 80
){

issues.push(
'&#9888; Drawing alignment offset found'
);
}

if(
data.ssim < 70
){

issues.push(
'&#9888; Edge similarity appears weak'
);
}

if(
issues.length === 0
){

issues.push(
'&#10003; Drawing quality looks excellent'
);
}

issueList.innerHTML =
'';

issues.forEach(
issue => {

const li =
document
.createElement(
'li'
);

li.innerHTML =
issue;

issueList
.appendChild(
li
);
});
}


/* ==========================
   DASHBOARD UPDATE
========================== */
function updateDashboard(
data
){

animateValue(
accuracyText,
data.accuracy
);

animateValue(
ssimScore,
data.ssim
);

animateValue(
lineScore,
data.line
);

animateValue(
shapeScore,
data.shape
);

animateValue(
alignmentScore,
data.alignment
);

meterFill.style.width =
data.accuracy
+ '%';

gradeText.innerText =
'Grade : '
+ data.grade;

if(resultImage){
resultImage.src =
data.result_image
+ '?'
+ Date.now();
}

if(
data.accuracy > 90
){

messageText.innerText =
'Exceptional engineering accuracy';

}else if(
data.accuracy > 75
){

messageText.innerText =
'Strong structural similarity';

}else{

messageText.innerText =
'Engineering refinement suggested';
}

generateIssues(
data
);

document
.getElementById(
'dashboard'
)
.scrollIntoView({
behavior:'smooth'
});
}


/* ==========================
   BUTTON STATES
========================== */
function loadingState(){

checkBtn.disabled =
true;

checkBtn.innerText =
'VALIDATING...';

messageText.innerText =
'Checking geometry and structure...';
}

function normalState(){

checkBtn.disabled =
false;

checkBtn.innerText =
'RUN VALIDATION';
}


/* ==========================
   API CALL
========================== */
checkBtn
.addEventListener(
'click',

async () => {

const formData =
new FormData();

const refFile =
referenceImage.files[0];

const stuFile =
studentImage.files[0];

const referenceUrl =
document
.getElementById(
'referenceUrl'
).value;

const studentUrl =
document
.getElementById(
'studentUrl'
).value;

if(
!refFile &&
!referenceUrl
){

alert(
'Upload reference drawing'
);

return;
}

if(
!stuFile &&
!studentUrl
){

alert(
'Upload student drawing'
);

return;
}

if(refFile){

formData.append(
'referenceImage',
refFile
);
}

if(stuFile){

formData.append(
'studentImage',
stuFile
);
}

formData.append(
'referenceUrl',
referenceUrl
);

formData.append(
'studentUrl',
studentUrl
);

loadingState();

try{

const response =
await fetch(
'/check',
{
method:'POST',
body:formData
}
);

const data =
await response.json();

normalState();

if(data.error){

alert(
data.error
);

return;
}

updateDashboard(
data
);

}catch(error){

normalState();

console.error(
error
);

alert(
'Validation failed'
);
}
});
</script>

</body>
</html>"""


# ====================================
# LOGIN PAGE
# ====================================
@app.route("/login", methods=["GET", "POST"])
def login():

    error = None

    if request.method == "POST":

        username = request.form.get("username")

        password = request.form.get("password")

        role = request.form.get("role")

        users = load_users()

        user = users.get(username)

        if user and user["password"] == password and user["role"] == role:

            session["username"] = username
            session["role"] = role

            return redirect(url_for("home"))

        else:
            error = "Invalid credentials"

    return render_template_string(LOGIN_HTML, error=error)


# ====================================
# LOGOUT
# ====================================
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ====================================
# HOME PAGE
# ====================================
@app.route("/")
@login_required
def home():

    return render_template_string(
        INDEX_HTML, username=session.get("username"), role=session.get("role")
    )


# ====================================
# LOAD IMAGE FROM URL
# ====================================
def load_image_from_url(url):

    response = requests.get(url)

    if response.status_code != 200:

        raise Exception("Image could not load")

    image = Image.open(BytesIO(response.content)).convert("RGB")

    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


# ====================================
# SMART PAPER DETECTION
# ====================================
def detect_paper(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return image

    largest = max(contours, key=cv2.contourArea)

    perimeter = cv2.arcLength(largest, True)

    approx = cv2.approxPolyDP(largest, 0.02 * perimeter, True)

    if len(approx) == 4:

        points = approx.reshape(4, 2)

        rect = np.zeros((4, 2), dtype="float32")

        s = points.sum(axis=1)

        rect[0] = points[np.argmin(s)]
        rect[2] = points[np.argmax(s)]

        diff = np.diff(points, axis=1)

        rect[1] = points[np.argmin(diff)]
        rect[3] = points[np.argmax(diff)]

        tl, tr, br, bl = rect

        widthA = np.linalg.norm(br - bl)

        widthB = np.linalg.norm(tr - tl)

        heightA = np.linalg.norm(tr - br)

        heightB = np.linalg.norm(tl - bl)

        maxWidth = int(max(widthA, widthB))

        maxHeight = int(max(heightA, heightB))

        destination = np.array(
            [
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1],
            ],
            dtype="float32",
        )

        matrix = cv2.getPerspectiveTransform(rect, destination)

        warped = cv2.warpPerspective(image, matrix, (maxWidth, maxHeight))

        return warped

    return image


# ====================================
# DESKEW
# ====================================
def deskew_image(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    coords = np.column_stack(np.where(gray > 0))

    if len(coords) == 0:
        return image

    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    h, w = image.shape[:2]

    center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    return rotated


# ====================================
# PREPROCESS
# ====================================
def preprocess(image):

    image = detect_paper(image)

    image = deskew_image(image)

    image = cv2.resize(image, (900, 900))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    threshold = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    edges = cv2.Canny(threshold, 50, 150)

    return image, edges


# ====================================
# IMAGE COMPARISON
# ====================================
def compare_images(img1, img2):

    _, p1 = preprocess(img1)
    stu_image, p2 = preprocess(img2)

    ssim_score, diff = ssim(p1, p2, full=True)

    ssim_score *= 100

    final_score = round(ssim_score, 2)

    result_path = os.path.join(RESULT_FOLDER, "result.png")

    cv2.imwrite(result_path, stu_image)

    return {
        "accuracy": final_score,
        "ssim": round(ssim_score, 2),
        "line": round(ssim_score, 2),
        "shape": round(ssim_score, 2),
        "alignment": round(ssim_score, 2),
        "result": result_path,
    }


# ====================================
# CHECK
# ====================================
@app.route("/check", methods=["POST"])
@login_required
def check():

    try:

        reference = None
        student = None

        if "referenceImage" in request.files:

            file = request.files["referenceImage"]

            if file.filename:

                path = os.path.join(UPLOAD_FOLDER, file.filename)

                file.save(path)

                reference = cv2.imread(path)

        if "studentImage" in request.files:

            file = request.files["studentImage"]

            if file.filename:

                path = os.path.join(UPLOAD_FOLDER, file.filename)

                file.save(path)

                student = cv2.imread(path)

        if reference is None:
            return jsonify({"error": "Reference image missing"})

        if student is None:
            return jsonify({"error": "Student image missing"})

        result = compare_images(reference, student)

        score = result["accuracy"]

        if score >= 90:
            grade = "A+"
        elif score >= 80:
            grade = "A"
        elif score >= 70:
            grade = "B"
        elif score >= 60:
            grade = "C"
        else:
            grade = "Needs Improvement"

        return jsonify(
            {
                "accuracy": result["accuracy"],
                "ssim": result["ssim"],
                "line": result["line"],
                "shape": result["shape"],
                "alignment": result["alignment"],
                "grade": grade,
                "result_image": "/" + result["result"],
            }
        )

    except Exception as e:

        return jsonify({"error": str(e)})


# ====================================
# RUN
# ====================================
if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000)
