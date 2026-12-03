---
title: "המודל הראשון: ציפור או לא"
group: "Fastai"
topic: 3
description: "המטרה של רוזנבלט מ-1957, היום, בכמה שורות Fastai: איסוף תמונות, ניקוי, DataBlock, אימון של resnet18 וחיזוי."
aliases: ["03-fastai/02-is-it-a-bird"]
---

ב-1957 [[01-foundations/02-the-artificial-neuron#2.2 הרעיון של רוזנבלט: לחפש נוירון|רוזנבלט רצה מכונה]] שמבדילה בין תמונות של ציפורים לתמונות של יער. היום עושים את זה בכמה שורות, בארבעה שלבים:

```mermaid
flowchart LR
    A["1. איסוף<br/>הורדת תמונות"] --> B["2. ניקוי<br/>מחיקת קבצים שבורים"]
    B --> C["3. DataBlock<br/>הכנת הדאטה"]
    C --> D["4. אימון<br/>vision_learner + fine_tune"]
    D --> E["5. שימוש<br/>predict"]
```

ובמונחים של [[01-foundations/03-the-learning-model|מודל הלמידה]]: הדאטה הוא תמונות עם התוויות `bird` ו-`forest`; משפחת ההיפותזות היא רשת `resnet18`; האלגוריתם הוא `fine_tune`; והמודל הוא ה-`learn` שמתקבל בסוף.

## 2.1 איסוף הדאטה

מחפשים תמונות במנוע חיפוש (DuckDuckGo), עם הפונקציה `search_images`, ומורידים אותן לשתי תיקיות: `bird_or_not/bird` ו-`bird_or_not/forest`. **שם התיקייה הוא התווית.** כדי לגוון, מחפשים לכל קטגוריה גם "photo", גם "sun photo" וגם "shade photo", ומקטינים את התמונות.

> [!example]- הקוד: הורדה והקטנה
> ```python
> from fastdownload import download_url
> from fastai.vision.all import *
>
> urls = search_images('bird photos', max_images=1)
> download_url(urls[0], 'bird.jpg', show_progress=False)
> Image.open('bird.jpg').to_thumb(256, 256)     # בודקים שהתמונה נראית תקינה
>
> searches = 'forest', 'bird'
> path = Path('bird_or_not')
> from time import sleep
>
> for o in searches:
>     dest = (path/o)
>     dest.mkdir(exist_ok=True, parents=True)
>     download_images(dest, urls=search_images(f'{o} photo'))
>     sleep(10)    # Pause between searches to avoid over-loading server
>     download_images(dest, urls=search_images(f'{o} sun photo'))
>     sleep(10)
>     download_images(dest, urls=search_images(f'{o} shade photo'))
>     sleep(10)
>     resize_images(path/o, max_size=400, dest=path/o)
> ```

## 2.2 ניקוי

תמונות מהאינטרנט לפעמים לא נפתחות. מוצאים אותן ומוחקים לפני האימון, כדי שהאימון לא יקרוס באמצע:

```python
failed = verify_images(get_image_files(path))
failed.map(Path.unlink)
```

## 2.3 הכנת הדאטה: DataBlock

ה-DataBlock מתאר ל-Fastai איך להפוך תיקייה של קבצים לדאטה שאפשר לאמן עליו:

```python
dls = DataBlock(
    blocks=(ImageBlock, CategoryBlock),     # הקלט תמונה, הפלט קטגוריה
    get_items=get_image_files,              # איפה הפריטים: כל קובצי התמונה
    splitter=RandomSplitter(valid_pct=0.2, seed=42),   # 20% לאימות
    get_y=parent_label,                     # התווית: שם התיקייה
    item_tfms=[Resize(192, method='squish')]           # כל תמונה ל-192x192
).dataloaders(path)

dls.show_batch(max_n=6)
```

כל פרמטר עונה על שאלה אחת. הפירוט המלא, צעד אחרי צעד, ב[[03-fastai/12-datablock|DataBlock]].

## 2.4 אימון

```python
learn = vision_learner(dls, resnet18, metrics=error_rate)
learn.fine_tune(3)
```

- `vision_learner` מחבר את הדאטה (`dls`), ארכיטקטורה (`resnet18`, [[02-neural-networks/07-from-neuron-to-network#1.3 ארכיטקטורה|רשת]] לתמונות), ומדד להצגה (`error_rate`, אחוז הטעויות על סט האימות).
- `fine_tune(3)` מאמן.

| epoch | train_loss | valid_loss | error_rate |
| --- | --- | --- | --- |
| 0 | 0.6068 | 0.7766 | 0.2400 |
| 0 | 0.1145 | 0.0455 | 0.0267 |
| 1 | 0.0655 | 0.0093 | 0.0000 |
| 2 | 0.0433 | 0.0080 | 0.0000 |

בתוך כמה שניות, **אפס טעויות** על תמונות שהמודל לא ראה באימון.

> [!info]- למה זה עובד כל כך מהר: Fine-tuning
> `resnet18` מגיעה **מאומנת מראש** (Pretrained) על מיליוני תמונות (ImageNet). היא כבר יודעת לזהות קצוות, מרקמים וצורות, כמו [[01-foundations/05-representation#5.4 התרומה הגדולה של רשתות נוירונים|השכבות שראינו בעניין הייצוג]]. לא צריך ללמד אותה לראות מאפס, רק להתאים אותה לבעיה שלנו. זה נקרא **למידת העברה (Transfer Learning)**.
>
> `fine_tune` עושה את זה בשני שלבים, ובגלל זה יש שתי טבלאות: קודם מאמן epoch אחד רק את השכבה האחרונה (החדשה), ואז מאמן את כל הרשת את מספר ה-epochs שביקשנו (3).

## 2.5 שימוש

```python
is_bird, _, probs = learn.predict(PILImage.create('bird.jpg'))
print(f"This is a: {is_bird}.")
print(f"Probability it's a bird: {probs[0]:.4f}")
```

`predict` מחזיר את המחלקה, את האינדקס שלה, ואת ההסתברות של כל מחלקה.

> [!אמלק] אמל"ק
> - **5 שלבים:** איסוף תמונות ← ניקוי (`verify_images`) ← `DataBlock` ← `vision_learner(...).fine_tune(3)` ← `predict`.
> - בתיקיות `bird/` ו-`forest/`, **שם התיקייה הוא התווית** (`parent_label`).
> - `resnet18` מאומנת מראש, ולכן מספיקים כמה epochs: **Transfer Learning**.
> - זה מודל הלמידה המוכר: דאטה (תמונות), משפחת היפותזות (`resnet18`), אלגוריתם (`fine_tune`), מודל (`learn`).

## ראו גם

- [[03-fastai/12-datablock|DataBlock]]: כל פרמטר, צעד אחרי צעד.
- [[03-fastai/13-choosing-a-model|בחירת מודל]]: למה `resnet18`, ומה עוד אפשר.
- [[01-foundations/06-data-and-generalization#6.4 Training, Validation, Test|Training, Validation, Test]]: מה זה `valid_loss`.
- [[03-fastai/14-exercise-1|תרגיל 1]]: עכשיו עם בעיה משלכם.
