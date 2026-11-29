// הגדרות הקורס: הקובץ היחיד שחובה לערוך בקורס חדש. כל השאר (עיצוב, רכיבים,
// פריסה) מגיע מריפו הבסיס, mta-notes/quartz-hebrew, שנמשך ל-.theme/ בכל בנייה.

import { createSite } from "./theme/site"

const repository = "mta-notes/deep-learning"

const site = await createSite({
  name: "למידה עמוקה",
  repository,
  baseUrl: "mta-notes.github.io/deep-learning",
  // מוח עם מעגלים, על סגול.
  icon: "brain-circuit",
  color: "#7e22ce",

  hero: {
    eyebrow: "סיכומי הקורס, סמסטר א' תשפ\"ז",
    title: "למידה עמוקה,",
    titleAccent: "מלמעלה למטה.",
    lead: "מהנוירון של רוזנבלט, דרך מודל הלמידה ועניין הייצוג, ועד אימון מודלים ב-Fastai ומימוש Gradient Descent מאפס. כל המושגים, עם קישורים ביניהם.",
    primary: { text: "להתחיל לקרוא" },
    secondary: { text: "הקוד ב-GitHub", href: `https://github.com/${repository}`, icon: "github" },
  },
})

export default site.config
export const layout = site.layout
