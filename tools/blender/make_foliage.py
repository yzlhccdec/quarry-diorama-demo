"""Paint the project's original alpha textures. Run with Python and Pillow."""
from math import atan2, cos, pi, sin
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).with_name('textures')
SIZE = 1024
rng = Random(3884)

def line(draw, points, color, width):
    draw.line(points, fill=color, width=width, joint='curve')


def leaf(canvas, base, angle, length, breadth, ivy=False):
    ux, uy = cos(angle), sin(angle)
    vx, vy = -uy, ux
    side = rng.uniform(-0.13, 0.13) * length

    def point(t, w):
        return (base[0] + length*t*ux + (w*breadth + side*sin(pi*t))*vx,
                base[1] + length*t*uy + (w*breadth + side*sin(pi*t))*vy)

    if ivy:
        profile = [(0, .1), (.18, .74), (.44, 1), (.47, .64), (.59, .46), (.78, .4), (1, 0)]
        edge = [point(t, w) for t, w in profile] + [point(t, -w*.92) for t, w in reversed(profile[:-1])]
    else:
        profile = []
        for i in range(30):
            t = i / 30
            w = sin(pi*t)**.78 * (1.16 - .37*t) * (1 if i % 2 else .86)
            profile.append((t, w))
        edge = [point(t, w) for t, w in profile] + [point(1, 0)]
        edge += [point(t, -w*(.91 + .12*sin(t*13))) for t, w in reversed(profile)]
    ox = int(min(x for x,y in edge)) - 3
    oy = int(min(y for x,y in edge)) - 3
    w = int(max(x for x,y in edge)) - ox + 4
    h = int(max(y for x,y in edge)) - oy + 4
    mask = Image.new('L', (w,h))
    ImageDraw.Draw(mask).polygon([(x-ox,y-oy) for x,y in edge], fill=255)
    texture = Image.new('RGB', (w,h))
    pixels = texture.load()
    bright = rng.uniform(.81, 1.23)
    green = rng.uniform(.89, 1.10)
    for y in range(h):
        for x in range(w):
            if not mask.getpixel((x,y)):
                continue
            dx, dy = x+ox-base[0], y+oy-base[1]
            t = (dx*ux+dy*uy)/length
            cross = (dx*vx+dy*vy-side*sin(pi*t))/breadth
            shade = bright*(.82 + .26*t + .16*cross - .13*abs(cross)**3)
            detail = 2.4*sin(t*39 + cross*16) + 1.8*sin(t*113 - cross*17) + rng.gauss(0, 1.8)
            fleck = rng.random() < .011
            pixels[x,y] = (max(0, int((40 if ivy else 62)*shade + detail + (12 if fleck else 0))),
                           max(0, int((94 if ivy else 116)*shade*green + detail)),
                           max(0, int((37 if ivy else 36)*shade + detail)))
    draw = ImageDraw.Draw(texture)

    def local(t, v):
        x,y = point(t,v)
        return x-ox,y-oy

    vein = (int(88*bright), int(129*bright), int(58*bright))
    line(draw, [local(t/20,0) for t in range(21)], vein, max(1, int(length/49)))
    for s in (-1,1):
        if ivy:
            spans = [(.12,.44,.86), (.19,.72,.35), (.37,.83,.28)]
        else:
            spans = [(t, t+.15, .9*sin(pi*(t+.15))**.8) for t in (.09,.22,.35,.47,.59,.70,.79)]
        for start, end, width in spans:
            line(draw, [local(start,0), local((start+end)/2, s*width*.64), local(end,s*width)], vein, 1)
            for f in (.38,.68):
                mid = start+(end-start)*f
                line(draw, [local(mid,s*width*f), local(mid+.065,s*width*min(.94,f+.24))],
                     (65,103,45), 1)
    texture.putalpha(mask.filter(ImageFilter.GaussianBlur(.46)))
    canvas.alpha_composite(texture, (ox,oy))


def branch(canvas, pts, width):
    draw = ImageDraw.Draw(canvas)
    line(draw, pts, (64,62,31,255), width)
    line(draw, [(x-1,y-1) for x,y in pts], (111,104,51,255), max(1,width//3))


def spray():
    img = Image.new('RGBA', (SIZE,SIZE))
    spine = [(490,970),(489,812),(505,646),(550,467),(570,310),(624,133)]
    branch(img, spine, 11)
    twigs = [((489,820), (334,735), (245,583)), ((502,687), (654,613), (729,450)),
             ((514,590), (369,480), (275,301)), ((546,475), (677,405), (767,235)),
             ((565,353), (457,266), (411,133)), ((583,267), (662,204), (695,118))]
    foliage = []
    for a,b,c in twigs:
        branch(img, [a,b,c], 6)
        for start,end in ((a,b),(b,c)):
            direction = atan2(end[1]-start[1],end[0]-start[0])
            for t,sgn in ((.42,-1),(.76,1)):
                p = tuple(s+(e-s)*t for s,e in zip(start,end))
                foliage.append((p,direction+sgn*rng.uniform(.70,1.29),rng.uniform(102,168),rng.uniform(30,48)))
        foliage.append((c,direction,rng.uniform(90,127),rng.uniform(26,39)))
    foliage.append((spine[-1],-1.35,106,32))
    foliage.sort(key=lambda v:v[0][1])
    for item in foliage:
        leaf(img,*item)
    return img


def ivy():
    img = Image.new('RGBA', (SIZE,SIZE))
    vines = [(228, 810, 13), (496, 949, 28), (774, 724, 39)]
    for x,stop,phase in vines:
        points = [(x+63*sin(y/151+phase)+22*sin(y/69),y) for y in range(20,stop,13)]
        branch(img, points, 8)
        for i,y in enumerate(range(57,stop,56)):
            s = -1 if i%2 else 1
            px = x+63*sin(y/151+phase)+22*sin(y/69)
            dy = rng.uniform(28,61)
            tip = (px+s*rng.uniform(21,64),y+dy)
            branch(img, [(px,y),tip], 3)
            leaf(img, tip, rng.uniform(.48,1.2) if s==1 else rng.uniform(1.96,2.72),
                 rng.uniform(58,124)*(1-.31*y/1024),rng.uniform(32,52), True)
    return img


def fence():
    size = 256
    img = Image.new('RGBA', (size,size))
    draw = ImageDraw.Draw(img)
    for direction in (-1,1):
        for intercept in range(-4, 8):
            x = intercept*64
            line(draw, [(x,0),(x+direction*size,size)], (93,98,94,225), 5)
            line(draw, [(x+1,0),(x+1+direction*size,size)], (174,179,173,230), 1)
    return img.resize((128,128), Image.Resampling.LANCZOS)


def tint(image, values):
    bands = image.split()
    return Image.merge('RGBA', [band.point(lambda x: min(255, round(x*amount**(1/2.2))))
                               for band,amount in zip(bands,values)] + [bands[3]])


if __name__ == '__main__':
    leaf_cards, ivy_cards, screen = spray(), ivy(), fence()
    for name, image in [('leaf_cluster_rgba.png',leaf_cards),('vine_rgba.png',ivy_cards),('fence_rgba.png',screen)]:
        assert image.getextrema()[-1] == (0, 255) or name == 'fence_rgba.png'
        image.save(OUT / name)
    for i, color in enumerate([(.83,.96,.73),(.97,1.0,.81),(.70,.83,.61),(1.06,1.01,.85)],1):
        tint(leaf_cards,color).save(OUT / f'leaf_cluster_tint_{i}.png')
    tint(ivy_cards,(.82,.94,.74)).save(OUT / 'vine_tint.png')
