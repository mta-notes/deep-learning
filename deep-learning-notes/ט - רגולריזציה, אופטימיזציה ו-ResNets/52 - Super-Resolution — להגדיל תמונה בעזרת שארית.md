---
publish: true
url: 09-training-and-resnets/52-super-resolution
description: "איך מגדילים תמונה בלי למרוח אותה: למה אין תשובה אחת נכונה, מה Bicubic עושה ומה חסר לו, הדרך מ-SRCNN עם 3 שכבות ל-VDSR עם 20, איפה כדאי להגדיל, ואיך PixelShuffle הופך ערוצים לפיקסלים."
---
# חלק 52: ‏Super-Resolution — להגדיל תמונה בעזרת שארית

ב[[ט - רגולריזציה, אופטימיזציה ו-ResNets/48 - מרשת עמוקה יותר ללמידת שארית#10.5 לראות שארית בעיניים|תחילת החלק]] השתמשנו בהגדלת תמונה כדי **לראות** שארית. עכשיו נפתור את המשימה עצמה. היא שימושית, והיא גם מבחן טוב להבנה: כמה החלטות שהיו ברורות מאליהן בסיווג מתהפכות כאן.

## 14.1 המשימה

> [!הגדרה] Super-Resolution מתמונה בודדת (SISR)
> מקבלים תמונה קטנה (LR), ומחזירים גרסה גדולה וחדה שלה (HR). ההנחה היא שהתמונה הקטנה נוצרה כך:
> $$I_{LR} = (I_{HR} * k)\downarrow_s + \; n$$
> טשטוש עם מסנן $k$, השארת פיקסל אחד מכל $s$ בכל ציר, ותוספת רעש $n$. הרשת צריכה ללכת בכיוון ההפוך.

בהגדלה פי 4, לתמונה הקטנה יש רק $\frac{1}{16}$ מהפיקסלים. את 93.75% הנותרים צריך להשלים.

איפה זה שימושי: סריקות MRI קצרות יותר, תצלומי לוויין, קריאת מסמכים מטושטשים, ומשחקים שמחשבים תמונה קטנה ומגדילים אותה בזמן אמת (DLSS).

**אין כאן תשובה אחת נכונה.** ניקח ארבעה פיקסלים, 10, ‏20, ‏30, ‏40, ונמצע אותם לפיקסל אחד: 25. גם 25, ‏25, ‏25, ‏25 נותן 25. וגם 0, ‏50, ‏0, ‏50. מי שרואה רק 25 לא יכול לדעת מה היה שם. בעיה כזו נקראת **Ill-Posed**: הרבה תמונות גדולות שונות מתכווצות לאותה תמונה קטנה.

אז איך בכל זאת אפשר? כי רוב האפשרויות לא נראות כמו תמונה אמיתית. רשת שראתה אלפי תמונות יודעת איך נראים קצה של חלון או שערה, ובוחרת השלמה **סבירה**. היא לא משחזרת את מה שהיה, היא מנחשת היטב. את ההבדל הזה חשוב לזכור, ונחזור אליו ב[[ט - רגולריזציה, אופטימיזציה ו-ResNets/53 - EDSR, מדדים ופונקציות טעות#15.6 חד או נכון|עמוד הבא]].

## 14.2 בלי רשת: אינטרפולציה

הדרך הפשוטה היא לחשב כל פיקסל חדש מהשכנים שלו:

| השיטה | מכמה שכנים | איך זה נראה |
| --- | --- | --- |
| **Nearest** | 1: מעתיקים את הקרוב | מדרגות |
| **Bilinear** | 4: ממוצע משוקלל | חלק, אבל מטושטש |
| **Bicubic** | 16: פולינום ממעלה 3 | הטוב מביניהן, ועדיין רך |

כולן משתמשות רק במה שיש בתמונה הקטנה. פרטים שנמחקו בהקטנה לא יחזרו מממוצע של שכנים. לכן ה-Bicubic הוא **בסיס** מצוין, והרשת צריכה להוסיף לו את השארית.

> [!info]- כמה בדיוק Bicubic כבר עושה
> במצגת כתוב "85% מהעבודה". זה תיאור כללי, ולא מדידה. מדדנו על שתי תמונות: בהגדלה פי 4 ה-Bicubic הסביר 93% ו-98% מהשונות של הפיקסלים, ובהגדלה פי 2 בין 96% ל-99%. השארית אכן ממוצעת סביב 0, אבל בקצוות חדים היא מגיעה גם ל-0.7, הרבה מעבר לטווח של $\pm 0.15$ שבשקף.

## 14.3 מ-SRCNN ל-VDSR: אותו קיר עומק

**SRCNN** (‏Dong ואחרים, 2014) הייתה הרשת הראשונה שניצחה את השיטות הקלאסיות. מגדילים ב-Bicubic, ומעבירים בשלוש קונבולוציות ($9 \times 9$, ‏$1 \times 1$, ‏$5 \times 5$) שמוציאות את התמונה **כולה**.

ואז ניסו להעמיק ל-4 ול-5 שכבות, וזה לא עזר, ולפעמים הזיק. (במצגת כתוב גם 10. במאמר עצרו ב-5.) עוד לפני ResNet, זה אותו [[ט - רגולריזציה, אופטימיזציה ו-ResNets/48 - מרשת עמוקה יותר ללמידת שארית#10.2 קיר העומק|קיר]]. וכמה שכבות זה מעט? כל פיקסל בפלט הושפע מ-$13 \times 13$ פיקסלים בלבד.

**VDSR** (‏Kim ואחרים, 2016) שברה את הקיר ברעיון שכבר מוכר:

$$\hat{I}_{HR} = I_{Bicubic} + f_\theta(I_{Bicubic})$$

‏20 שכבות של $3 \times 3$, שלומדות **רק את השארית**. החיבור הזה נקרא **Global Skip**: קיצור דרך אחד, מהקלט ועד הפלט, מעל כל הרשת.

- **עמוק יותר:** ‏20 שכבות נותנות [[ז - רשתות קונבולוציה/28 - היפר-פרמטרים — גודל, צעד וריפוד#3.6 השדה הקולט|שדה קולט]] של $41 \times 41$. מספיק כדי לזהות שהפיקסל שייך לקו ישר ארוך.
- **מהיר יותר:** קצב למידה גדול פי 10,000 משל SRCNN, בעזרת [[ט - רגולריזציה, אופטימיזציה ו-ResNets/42 - גרדיאנטים יציבים — אתחול ונרמול#4.5 Gradient Clipping: חגורת בטיחות|Gradient Clipping]]. אימון של שעות במקום ימים.

כמה תורם החיבור לבדו? אותה רשת קטנה, איתו ובלעדיו:

<figure class="dl-fig"><svg viewBox="0 0 530 270" width="530" role="img" aria-label="test PSNR during training with and without a global residual connection" xmlns="http://www.w3.org/2000/svg" font-family="inherit"><line x1="50.0" y1="25.0" x2="50.0" y2="225.0" style="stroke:currentColor" opacity="0.35"/><line x1="50.0" y1="225.0" x2="460.0" y2="225.0" style="stroke:currentColor" opacity="0.35"/><line x1="50.0" y1="225.0" x2="460.0" y2="225.0" style="stroke:currentColor" opacity="0.1"/><text x="44.0" y="229.0" text-anchor="end" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">18</text><line x1="50.0" y1="175.0" x2="460.0" y2="175.0" style="stroke:currentColor" opacity="0.1"/><text x="44.0" y="179.0" text-anchor="end" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">20</text><line x1="50.0" y1="125.0" x2="460.0" y2="125.0" style="stroke:currentColor" opacity="0.1"/><text x="44.0" y="129.0" text-anchor="end" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">22</text><line x1="50.0" y1="75.0" x2="460.0" y2="75.0" style="stroke:currentColor" opacity="0.1"/><text x="44.0" y="79.0" text-anchor="end" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">24</text><line x1="50.0" y1="25.0" x2="460.0" y2="25.0" style="stroke:currentColor" opacity="0.1"/><text x="44.0" y="29.0" text-anchor="end" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">26</text><text x="50.0" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">0</text><text x="118.3" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">100</text><text x="186.7" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">200</text><text x="255.0" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">300</text><text x="323.3" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">400</text><text x="391.7" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">500</text><text x="460.0" y="241.0" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7" direction="ltr">600</text><text x="255.0" y="261.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.8">צעדי אימון</text><text x="50.0" y="14.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.8" direction="ltr">PSNR</text><path d="M50.0,63.0 L460.0,63.0" fill="none" style="stroke:currentColor" stroke-width="2" stroke-dasharray="2 4" opacity="0.75"/><path d="M50.0,123.0 L56.8,68.0 L67.1,64.0 L84.2,62.8 L118.3,61.0 L152.5,59.3 L186.7,58.8 L255.0,58.0 L323.3,58.2 L391.7,57.7 L460.0,57.0" fill="none" style="stroke:var(--secondary)" stroke-width="3"/><path d="M65.1,225.0 L67.1,190.5 L84.2,144.5 L118.3,103.5 L152.5,129.3 L186.7,85.0 L255.0,74.0 L323.3,69.0 L391.7,73.7 L460.0,66.5" fill="none" style="stroke:currentColor" stroke-width="2" opacity="0.75"/><text x="255.0" y="42.5" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor" opacity="1">לומדת רק את השארית</text><text x="275.5" y="115.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">לומדת את כל התמונה</text><text x="468.0" y="79.0" text-anchor="start" font-size="11" fill="currentColor" opacity="0.8" direction="ltr">Bicubic</text></svg><figcaption>אותה רשת קטנה (6 בלוקים, 32 ערוצים, הגדלה פי 2), פעם עם חיבור גלובלי לתמונת Bicubic ופעם בלעדיו. הרצה אמיתית על שתי תמונות, נבדק על חלק שלא היה באימון.</figcaption></figure>

עם החיבור הרשת עוברת את ה-Bicubic מוקדם וממשיכה משם. בלעדיו היא מתחילה מתמונה חסרת משמעות, ואחרי 600 צעדים עדיין רק מגיעה לרמה של ה-Bicubic.

> [!info]- אותו בלוק, שוב ושוב: DRCN ו-DRRN
> ל-VDSR יש 668 אלף פרמטרים. אפשר בפחות? **DRCN** (2016) מפעילה את **אותה** שכבה 16 פעמים, ו-**DRRN** (2017) מפעילה יחידה שיורית אחת 25 פעמים. המשקלים משותפים, אז העומק גדל ל-52 שכבות ומספר הפרמטרים הוא בערך חצי מזה של VDSR.
>
> למה זה בכלל עובד? כי כל סיבוב עושה אותו סוג של עבודה: לוקח תמונה ומחדד אותה עוד קצת. זה [[ט - רגולריזציה, אופטימיזציה ו-ResNets/50 - למה קיצורי דרך עובדים#12.1 סכום במקום מכפלה|העידון ההדרגתי]] בגרסה הכי מפורשת שלו. שימו לב שזה חוסך **פרמטרים**, לא חישוב.

## 14.4 איפה להגדיל: בהתחלה או בסוף

ל-VDSR יש בזבוז גדול. היא מגדילה **קודם**, ואז כל 20 השכבות עובדות על תמונה גדולה. ותמונת ה-Bicubic לא מכילה שום מידע שלא היה בקטנה. חישבנו אותו מידע על פי 16 יותר פיקסלים.

**הרעיון:** לעבוד על התמונה הקטנה, ולהגדיל רק בסוף.

```mermaid
flowchart TD
    subgraph LATE["הגדלה בסוף: EDSR"]
        direction TB
        b1["תמונה קטנה<br/>128×128"] --> b2["כל הבלוקים<br/>על 128×128"] --> b3["הגדלה נלמדת"] --> b4["פלט<br/>512×512"]
    end
    subgraph EARLY["הגדלה בהתחלה: VDSR"]
        direction TB
        a1["תמונה קטנה<br/>128×128"] --> a2["Bicubic"] --> a3["כל השכבות<br/>על 512×512"] --> a4["פלט<br/>512×512"]
    end
```

| הגדלה פי 4, ‏16 בלוקים של 64 ערוצים | בהתחלה | בסוף |
| --- | --- | --- |
| פיקסלים בכל מפה | 262,144 | 16,384 |
| חישוב | 320 מיליארד כפלים | 32.5 מיליארד |
| מי מגדיל | נוסחה קבועה | שכבה **נלמדת** |

הבלוקים עצמם זולים פי 16. שכבות ההגדלה בסוף עובדות על מפות גדולות יותר ואוכלות חלק מהרווח, ולכן בסך הכול החיסכון הוא פי 10 בערך. (במצגת כתוב פי 14. זה תלוי כמה כבד הזנב.)

## 14.5 PixelShuffle: לקפל ערוצים לפיקסלים

נשארה שאלה: איך רשת מגדילה תמונה בסוף? קונבולוציה רגילה יודעת לשנות את מספר **הערוצים**, לא להוסיף פיקסלים. אז **Shi ואחרים** (2016) הפכו את הבעיה: ניצור את הפיקסלים החדשים כערוצים, ואז רק נסדר אותם מחדש.

> [!אלגוריתם] Sub-Pixel Convolution
> 1. קונבולוציה רגילה על התמונה הקטנה, שמוציאה פי $r^2$ ערוצים: ‏$C \to C \cdot r^2$.
> 2. ‏`nn.PixelShuffle(r)`: כל $r^2$ ערוצים מתקפלים לריבוע של $r \times r$ פיקסלים.
>
> $$(C \cdot r^2,\; H,\; W) \;\longrightarrow\; (C,\; rH,\; rW)$$

<figure class="dl-fig"><svg viewBox="0 0 540 245" width="540" role="img" aria-label="pixel shuffle rearranges four 2x2 channels into one 4x4 channel" xmlns="http://www.w3.org/2000/svg" font-family="inherit"><text x="56.0" y="32.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">ערוץ 0</text><rect x="20" y="40" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="38.0" y="62.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">10</text><rect x="56" y="40" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="74.0" y="62.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">11</text><rect x="20" y="76" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="38.0" y="98.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">12</text><rect x="56" y="76" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="74.0" y="98.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">13</text><text x="166.0" y="32.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">ערוץ 1</text><rect x="130" y="40" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="148.0" y="62.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">20</text><rect x="166" y="40" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="184.0" y="62.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">21</text><rect x="130" y="76" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="148.0" y="98.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">22</text><rect x="166" y="76" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="184.0" y="98.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">23</text><text x="56.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">ערוץ 2</text><rect x="20" y="155" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="38.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">30</text><rect x="56" y="155" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="74.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">31</text><rect x="20" y="191" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="38.0" y="213.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">32</text><rect x="56" y="191" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="74.0" y="213.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">33</text><text x="166.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">ערוץ 3</text><rect x="130" y="155" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="148.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">40</text><rect x="166" y="155" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="184.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">41</text><rect x="130" y="191" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="148.0" y="213.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">42</text><rect x="166" y="191" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="184.0" y="213.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">43</text><text x="292.0" y="120.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">PixelShuffle(2)</text><path d="M245,135 L335,135 M327,129 L335,135 L327,141" fill="none" style="stroke:currentColor" stroke-width="2"/><rect x="370" y="62" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="388.0" y="84.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">10</text><rect x="406" y="62" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="424.0" y="84.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">20</text><rect x="442" y="62" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="460.0" y="84.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">11</text><rect x="478" y="62" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="496.0" y="84.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">21</text><rect x="370" y="98" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="388.0" y="120.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">30</text><rect x="406" y="98" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="424.0" y="120.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">40</text><rect x="442" y="98" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="460.0" y="120.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">31</text><rect x="478" y="98" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="496.0" y="120.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">41</text><rect x="370" y="134" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="388.0" y="156.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">12</text><rect x="406" y="134" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="424.0" y="156.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">22</text><rect x="442" y="134" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.75;stroke:currentColor;stroke-opacity:.5"/><text x="460.0" y="156.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">13</text><rect x="478" y="134" width="36" height="36" style="fill:var(--secondary);fill-opacity:0.3;stroke:currentColor;stroke-opacity:.5"/><text x="496.0" y="156.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">23</text><rect x="370" y="170" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="388.0" y="192.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">32</text><rect x="406" y="170" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="424.0" y="192.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">42</text><rect x="442" y="170" width="36" height="36" style="fill:currentColor;fill-opacity:0.45;stroke:currentColor;stroke-opacity:.5"/><text x="460.0" y="192.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">33</text><rect x="478" y="170" width="36" height="36" style="fill:currentColor;fill-opacity:0.12;stroke:currentColor;stroke-opacity:.5"/><text x="496.0" y="192.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1" direction="ltr">43</text><text x="442.0" y="54.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="1">ערוץ אחד, 4×4</text></svg><figcaption>כל ארבעת הערוצים מתקפלים לתמונה אחת. הפינה השמאלית העליונה (10, 20, 30, 40) היא אותו פיקסל בארבעת הערוצים.</figcaption></figure>

השלב השני הוא סידור בלבד, בלי אף פרמטר. כל הלמידה נמצאת בקונבולוציה: היא לומדת שערוץ 0 אחראי לפינה השמאלית העליונה של כל ריבוע, ערוץ 1 לימנית העליונה, וכן הלאה.

> [!שאלה]- שאלה בסגנון מבחן: למה בהגדלה פי 4 עדיף פעמיים `PixelShuffle(2)` על פעם אחת `PixelShuffle(4)`?
> עם 64 ערוצים, הגדלה פי 4 בבת אחת צריכה קונבולוציה ל-$64 \cdot 16 = 1024$ ערוצים: ‏590 אלף משקלים. שתי הגדלות פי 2 צריכות כל אחת $64 \cdot 4 = 256$ ערוצים: ‏147 אלף כל אחת, יחד 295 אלף. חצי.
>
> והרווח השני: הקונבולוציה השנייה כבר רואה את התוצאה של ההגדלה הראשונה, אז היא יכולה לתקן אותה. במקום קפיצה אחת גדולה, שני צעדים קטנים. המחיר: השנייה רצה על מפה גדולה פי 4, אז **בחישוב** אין חיסכון.

## 14.6 דפוס לוח השחמט

הדרך הוותיקה להגדיל היא [[ז - רשתות קונבולוציה/28 - היפר-פרמטרים — גודל, צעד וריפוד|קונבולוציה הפוכה]] (`ConvTranspose2d`): כל פיקסל קטן "מצייר" חלון שלם בפלט, והחלונות נסכמים. הבעיה היא החפיפה. עם חלון 3 וצעד 2, בכל ציר פיקסל אחד מקבל תרומה מחלון אחד, והשכן שלו משניים. בשני ממדים מספר התרומות מתחלף: 4, ‏2, ‏4, ‏2 בשורה אחת, ו-2, ‏1, ‏2, ‏1 בשורה שמתחתיה. התוצאה היא דפוס של **לוח שחמט** על אזורים חלקים.

ב-PixelShuffle כל פיקסל מחושב מאותו מספר של ערכים, אז אין חפיפה לא אחידה.

> [!מלכודת] אבל PixelShuffle לא חסין
> במצגת כתוב שהתוצאה שלו נקייה לחלוטין. בדקנו: נתנו לשכבות עם משקלים אקראיים תמונה **אחידה**, ומדדנו כמה הפלט משתנה מפיקסל לפיקסל. ב-PixelShuffle הדפוס היה חזק בדיוק כמו בקונבולוציה הפוכה. הסיבה פשוטה: ארבעת הערוצים מתחילים ממשקלים **שונים**, אז ארבעת הפיקסלים בכל ריבוע יוצאים שונים.
>
> האימון מתקן את זה בדרך כלל, אבל לא תמיד עד הסוף. שני פתרונות: אתחול **ICNR**, שנותן לארבעת הערוצים משקלים זהים בהתחלה, או להגדיל ב-Nearest ואחריו קונבולוציה רגילה.

> [!אמלק] אמל"ק
> - **המשימה:** להשלים פיקסלים חסרים (93.75% בהגדלה פי 4). אין תשובה יחידה, והרשת בוחרת השלמה **סבירה**.
> - **Bicubic** נותן צבע ומבנה, וחסרים לו הקצוות. **VDSR:** ‏$\hat{I}_{HR} = I_{Bicubic} + f_\theta(I_{Bicubic})$. ‏20 שכבות במקום 3.
> - **להגדיל בסוף:** הבלוקים עובדים על התמונה הקטנה, וזולים פי 16.
> - **PixelShuffle:** ‏$(Cr^2, H, W) \to (C, rH, rW)$. קונבולוציה לומדת, והסידור מחדש חינם.
> - **לוח שחמט** מגיע מחפיפה לא אחידה בקונבולוציה הפוכה. PixelShuffle מסיר את החפיפה, ואתחול ICNR מסיר גם את מה שנשאר.

## ראו גם

- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/48 - מרשת עמוקה יותר ללמידת שארית|מרשת עמוקה יותר ללמידת שארית]]: אותו רעיון, בתוך הרשת.
- [[ג - Fastai/13 - בחירת מודל וסגמנטציה#4.3 סגמנטציה (Segmentation)|סגמנטציה]]: עוד משימה שבה הפלט הוא תמונה.
- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/53 - EDSR, מדדים ופונקציות טעות|EDSR, מדדים ופונקציות טעות]]: הבלוק שמתאים למשימה, ואיך יודעים שהתמונה טובה.
- [[ט - רגולריזציה, אופטימיזציה ו-ResNets/54 - ResNet בקוד ודף נוסחאות#16.2 רשת להגדלת תמונה|MiniEDSR בקוד]]: כל מה שכאן, ב-25 שורות.
