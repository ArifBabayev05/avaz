from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1080, 1350
PAPER = "#efeee9"
INK = "#10110f"
MUTED = "#686a63"
LINE = "#d1d0c9"
LIME = "#d8ff35"
WHITE = "#fafaf6"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, index=0):
    return ImageFont.truetype(FONT, size, index=index)


def background():
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    for x in (72, 324, 576, 828, 1008):
        d.line((x, 0, x, H), fill=LINE, width=1)
    return im


def wrapped(draw, text, xy, f, fill, max_width, gap=10, max_lines=None):
    x, y = xy
    words = text.split()
    lines, line = [], ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=f)[2] <= max_width:
            line = candidate
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    if max_lines:
        lines = lines[:max_lines]
    for row in lines:
        draw.text((x, y), row, font=f, fill=fill)
        y += f.size + gap
    return y


def topbar(im, n, tag="AVAZ / TEXNİKİ PƏRDƏARXASI"):
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((72, 54, 112, 94), radius=20, fill=LIME, outline=INK, width=1)
    d.text((82, 59), "A", font=font(28, 1), fill=INK)
    d.text((132, 63), tag, font=font(19, 1), fill=INK)
    d.text((930, 63), f"{n:02d} / 06", font=font(17), fill=MUTED)
    d.line((72, 116, 1008, 116), fill=INK, width=2)


def orb(draw, cx, cy, r):
    for step in range(r, 0, -1):
        t = step / r
        c = (int(216 + (65 - 216) * (1 - t)), int(255 + (105 - 255) * (1 - t)), int(53 + (0 - 53) * (1 - t)))
        draw.ellipse((cx-step, cy-step, cx+step, cy+step), fill=c)
    draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=INK, width=3)
    draw.arc((cx-r-25, cy-r-25, cx+r+25, cy+r+25), 205, 338, fill=INK, width=2)


def panel(draw, box, title, body, index=None, dark=False):
    x1, y1, x2, y2 = box
    fill = INK if dark else WHITE
    text = WHITE if dark else INK
    secondary = "#b7b9b0" if dark else MUTED
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=INK, width=2)
    if index is not None:
        draw.ellipse((x1+20, y1+20, x1+60, y1+60), fill=LIME, outline=INK, width=1)
        draw.text((x1+31, y1+25), str(index), font=font(22, 1), fill=INK)
        title_y = y1+82
    else:
        title_y = y1+25
    wrapped(draw, title, (x1+24, title_y), font(27, 1), text, x2-x1-48, 5, 2)
    wrapped(draw, body, (x1+24, title_y+66), font(20), secondary, x2-x1-48, 7)


def draw_arrow(draw, p1, p2, fill=INK, width=4):
    draw.line((p1, p2), fill=fill, width=width)
    a = math.atan2(p2[1]-p1[1], p2[0]-p1[0])
    for da in (2.55, -2.55):
        q = (p2[0]+18*math.cos(a+da), p2[1]+18*math.sin(a+da))
        draw.line((p2, q), fill=fill, width=width)


def slide_cover():
    im = background(); topbar(im, 1)
    d = ImageDraw.Draw(im)
    d.text((72, 178), "AZƏRBAYCAN DİLİ ÜÇÜN", font=font(21, 1), fill=MUTED)
    wrapped(d, "Səs modeli necə qurulur?", (72, 236), font(67, 1), INK, 850, 2, 3)
    wrapped(d, "Avaz TTS-in real arxitekturası, təlim qərarları və keyfiyyət yoxlamaları.", (72, 490), font(27), MUTED, 820, 9, 3)
    orb(d, 770, 895, 190)
    for i in range(5):
        y = 780 + i*58
        d.arc((80, y-45, 525, y+45), 190, 350, fill=INK, width=2)
    d.text((72, 1190), "FROM TEXT TO SPEECH, WITH MEASUREMENT AT EVERY STEP", font=font(17, 1), fill=INK)
    d.text((72, 1245), "AZCALL  ·  AVAZ", font=font(16, 1), fill=MUTED)
    return im


def slide_data():
    im=background(); topbar(im,2); d=ImageDraw.Draw(im)
    d.text((72,165),"01 / DANIŞIQ DATASI",font=font(20,1),fill=MUTED)
    wrapped(d,"Əvvəlcə danışıq datasını təmizlədik.",(72,215),font(52,1),INK,880,3,3)
    panel(d,(72,405,510,705),"41.84 saatlıq hovuz","10,901 kliplik ilkin danışıq materialı. Bu rəqəm seçimdən əvvəlki hovuzdur; hamısı təlimə daxil deyil.","A")
    panel(d,(566,405,1008,705),"Transkript razılaşması","ASR modellərinin razılaşması ≥ 0.85 olan kliplər sonrakı audio və danışan keyfiyyəti filtrlərinə keçdi.","B")
    panel(d,(72,750,1008,1035),"Danışan və audio seçimi","Klip müddəti, audio təmizliyi və danışan klasterləri yoxlanır. Eyni adamın müxtəlif epizodlardakı səsi mümkün qədər birləşdirilir.",dark=True)
    wrapped(d,"Nəticə: model yalnız çox saat görmür, daha uyğun və ardıcıl danışıq nümunələri görür.",(72,1090),font(25,1),INK,900,8,3)
    return im


def slide_text():
    im=background(); topbar(im,3); d=ImageDraw.Draw(im)
    d.text((72,165),"02 / AZƏRBAYCANCA MƏTN FRONTEND-İ",font=font(20,1),fill=MUTED)
    wrapped(d,"Modeldən əvvəl mətn düzgün hazırlanmalıdır.",(72,215),font(48,1),INK,910,4,3)
    panel(d,(72,405,510,705),"Normallaşdırma","Tarix, rəqəm, telefon, qısaltma və Azərbaycan hərfləri danışıq üçün uyğun formaya salınır.",1)
    panel(d,(566,405,1008,705),"Spoken-form leksikonu","Bakı tələffüzündə fərqli deyilən seçilmiş alınma sözlər üçün idarə olunan tələffüz xəritəsi var.",2)
    panel(d,(72,750,1008,1035),"Məna sərhədlərində chunking","Uzun mətni bütöv vermək əvəzinə cümlə və məna hissələrinə bölürük. Bu, erkən dayanma riskini azaldır.",3,dark=True)
    d.text((72,1110),"MƏTN  /  NORMALİZƏ OLUNMUŞ MƏTN  /  T3",font=font(25,1),fill=INK)
    return im


def slide_model():
    im=background(); topbar(im,4); d=ImageDraw.Draw(im)
    d.text((72,165),"03 / T3 FINE-TUNING",font=font(20,1),fill=MUTED)
    wrapped(d,"T3 mətni nitq tokenlərinə çevirir.",(72,215),font(50,1),INK,900,4,3)
    # pipeline blocks
    panel(d,(72,440,330,700),"AZ text","normalized input",1)
    panel(d,(410,440,670,700),"T3","text + speaker reference",2,dark=True)
    panel(d,(750,440,1008,700),"Speech tokens","acoustic sequence",3)
    draw_arrow(d,(340,566),(397,566)); draw_arrow(d,(680,566),(737,566))
    d.rounded_rectangle((72,770,1008,1000),radius=18,fill=LIME,outline=INK,width=2)
    wrapped(d,"Avaz v1 üçün seçilmiş checkpoint",(105,810),font(32,1),INK,840,6,2)
    wrapped(d,"Chatterbox Multilingual T3-ün Azərbaycan dili üçün fine-tune-u. Təlim fp16 ilə, LR 5e-6-də, batch 8 × accumulation 2 parametrlərində aparılıb.",(105,875),font(22),INK,840,7,4)
    wrapped(d,"Model sıfırdan yaradılmayıb: mövcud multilingual baza Azərbaycan dili və danışıq datası ilə uyğunlaşdırılıb.",(72,1060),font(24),MUTED,900,8,3)
    return im


def slide_vocoder():
    im=background(); topbar(im,5); d=ImageDraw.Draw(im)
    d.text((72,165),"04 / WAVEFORM GENERATION",font=font(20,1),fill=MUTED)
    wrapped(d,"S3Gen tokenlərdən səs yaradır.",(72,215),font(50,1),INK,900,4,3)
    panel(d,(72,440,500,730),"T3 speech tokens","Mətnin fonetik məzmunu və T3-in öyrəndiyi danışıq ardıcıllığı.",1)
    panel(d,(580,440,1008,730),"S3Gen","Speech token-ləri 24 kHz səs dalğasına çevirən generasiya mərhələsi.",2,dark=True)
    draw_arrow(d,(510,580),(570,580))
    # stylized waveform
    center=910
    pts=[]
    for x in range(100,1000,5):
        amp=34+18*math.sin(x*.017)+8*math.sin(x*.043)
        pts.append((x,930+amp*math.sin(x*.08)))
    d.line(pts,fill=INK,width=4)
    d.text((72,1045),"HYBRID REFERENCE",font=font(18,1),fill=MUTED)
    wrapped(d,"T3 conditioning və S3Gen üçün fərqli keyfiyyətli referanslar seçilib: tələffüz sabitliyi və təmiz tembr ayrıca idarə olunur.",(72,1090),font(23),INK,900,8,4)
    return im


def slide_eval():
    im=background(); topbar(im,6); d=ImageDraw.Draw(im)
    d.text((72,165),"05 / EVALUATION",font=font(20,1),fill=MUTED)
    wrapped(d,"Loss təkbaşına checkpoint seçmir.",(72,215),font(50,1),INK,900,4,3)
    metrics=[("WER proxy","test · dialogue · long"),("Tamlıq","erkən dayanma / təkrar"),("Prosodiya","F0 · pauza · sürət"),("Qulaq testi","kor A/B dinləmə")]
    for i,(a,b) in enumerate(metrics):
        x=72+(i%2)*476; y=390+(i//2)*200
        panel(d,(x,y,x+440,y+185),a,b,i+1,dark=(i==3))
    d.rounded_rectangle((72,790,1008,1010),radius=18,fill=LIME,outline=INK,width=2)
    d.text((105,818),"AVAZ V1  ·  DAXİLİ ASR-PROXY WER",font=font(18,1),fill=INK)
    d.text((105,855),"0.030",font=font(46,1),fill=INK)
    d.text((360,855),"0.032",font=font(46,1),fill=INK)
    d.text((625,855),"0.054",font=font(46,1),fill=INK)
    d.text((105,916),"test",font=font(17),fill=MUTED)
    d.text((360,916),"dialogue",font=font(17),fill=MUTED)
    d.text((625,916),"long",font=font(17),fill=MUTED)
    wrapped(d,"Daxili ASR-proxy ölçümüdür; xarici benchmark və ya insan qiyməti deyil.",(105,960),font(15),INK,850,3,2)
    d.rounded_rectangle((72,1040,1008,1190),radius=18,fill=INK,outline=INK,width=2)
    wrapped(d,"Növbəti iş: sual növləri üçün ayrıca benchmark və intonasiya ölçüsü.",(105,1080),font(25,1),WHITE,850,7,3)
    d.text((72,1235),"Avaz-ı dinlə: avaz-ai.vercel.app",font=font(23,1),fill=INK)
    return im


def make_slides():
    slides=[slide_cover(),slide_data(),slide_text(),slide_model(),slide_vocoder(),slide_eval()]
    for i,im in enumerate(slides,1):
        im.save(OUT/f"slide-{i:02d}.png",optimize=True)
    slides[0].save(OUT/"post-02-technical-carousel.pdf",save_all=True,append_images=slides[1:],resolution=144)


def make_launch_cover():
    art = Image.open(OUT/"post-01-avaz-artwork.png").convert("RGB")
    d = ImageDraw.Draw(art)
    d.rounded_rectangle((66, 62, 116, 112), radius=25, fill=LIME, outline=INK, width=2)
    d.text((78, 67), "A", font=font(34, 1), fill=INK)
    d.text((138, 75), "AVAZ", font=font(26, 1), fill=INK)
    d.text((70, 165), "AZƏRBAYCAN DİLİNDƏ", font=font(22, 1), fill=MUTED)
    d.text((66, 205), "danışan AI.", font=font(58, 1), fill=INK)
    d.text((70, 1204), "MƏTN  -  SƏS  ·  NİTQ  -  ANLAYIŞ", font=font(20, 1), fill=INK)
    art.save(OUT/"post-01-avaz-launch.png", optimize=True)


def pipeline_frame(frame, total=48):
    w,h=1200,675
    im=Image.new("RGB",(w,h),PAPER); d=ImageDraw.Draw(im)
    d.text((60,38),"AVAZ  /  TEXNİKİ PƏRDƏARXASI",font=font(23,1),fill=INK)
    d.text((60,81),"Bir cümlə Avaz-dan necə keçir?",font=font(36,1),fill=INK)
    d.line((60,130,1140,130),fill=INK,width=2)
    labels=[("MƏTN","Salam, necəsiniz?"),("HAZIRLIQ","yazılış + tələffüz"),("T3","mətndən nitq tokeni"),("S3GEN","tokenlərdən audio"),("YOXLA","ASR + qulaqla")]
    xs=[65,295,525,755,985]
    for i,(head,sub) in enumerate(labels):
        x=xs[i]
        fill=LIME if i in (1,2,3) else WHITE
        d.rounded_rectangle((x,270,x+175,420),radius=20,fill=fill,outline=INK,width=2)
        d.text((x+18,294),head,font=font(20,1),fill=INK)
        wrapped(d,sub,(x+18,340),font(17),MUTED,139,5,3)
        if i<4:
            draw_arrow(d,(x+180,345),(xs[i+1]-12,345),INK,3)
    # moving packet along four edges
    progress=(frame%(total-1))/(total-1)*4
    seg=min(3,int(progress)); t=progress-seg
    px=xs[seg]+182+(xs[seg+1]-xs[seg]-194)*t
    py=345+math.sin(frame*math.pi/8)*7
    d.ellipse((px-13,py-13,px+13,py+13),fill=LIME,outline=INK,width=3)
    d.text((60,535),"Öyrət. Dinlə. Ölç. Yenilə.",font=font(24,1),fill=MUTED)
    d.text((60,615),"AZCALL  ·  AVAZ",font=font(16,1),fill=INK)
    return im


def make_gif():
    frames=[pipeline_frame(i) for i in range(48)]
    frames[0].save(OUT/"post-02-pipeline.gif",save_all=True,append_images=frames[1:],duration=90,loop=0,optimize=True)


if __name__=="__main__":
    make_launch_cover()
    make_slides()
    make_gif()
