import type { TemplateId } from '../types/studio';

export interface PythonTemplateEntry {
  id: TemplateId;
  filename: string;
  url: string;
  title: string;
  englishName: string;
  category: string;
  description: string;
  defaultSignature: string;
  accent?: string;
}

const BASE = import.meta.env.BASE_URL;

/**
 * Single-file Python template registry.
 * Each template is one standalone, unchanged Python file executed in Pyodide.
 */
export const PYTHON_TEMPLATES: PythonTemplateEntry[] = [
  {
    id: 'sunlit-tulip-bouquet',
    filename: 'sunlit_tulip_bouquet.py',
    url: `${BASE}assets/aistudio/sunlit_tulip_bouquet.py?v=2`,
    title: 'باقة التوليب المشمسة (Python)',
    englishName: 'Sunlit Tulip Bouquet',
    category: 'باقات',
    description:
      'يُشغَّل كود باقة التوليب المشمسة الأصلي كما هو دون تعديل داخل Pyodide بنفس أسلوب باقة الفاوانيا: ظهور تدريجي للورق والسيقان والأوراق والأغصان، تفتّح التوليب ثلاثي الأبعاد، تمايل السيقان والفيونكة، بتلات متساقطة، أشعة شمس وغبار ذهبي مع شريط الكود والتوقيع.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f472b6',
  },
  {
    id: 'peony-vase',
    filename: 'peony_bouquet.py',
    url: `${BASE}assets/aistudio/peony_bouquet_8fc853fe.py?v=2`,
    title: 'باقة الفاوانيا (Python)',
    englishName: 'Peony Bouquet',
    category: 'باقات',
    description:
      'يُشغَّل ملف بايثون الأصلي كما هو دون تعديل داخل المتصفح عبر Pyodide (مع numpy و pillow و DejaVuSansMono.ttf) مع شريط الكود والتوقيع.',
    defaultSignature: 'ahm3d.dev',
    accent: '#d9587a',
  },
  {
    id: 'particle-butterfly',
    filename: 'morpho_butterfly.py',
    url: `${BASE}assets/aistudio/morpho_butterfly.py?v=4`,
    title: 'فراشة المورفو المضيئة',
    englishName: 'Morpho Butterfly',
    category: 'طبيعة',
    description:
      'ملف بايثون مستقل بنفس أسلوب الحروف والـ Bloom: أجنحة قزحية زرقاء بعروق بارزة وحواف مخملية ونقاط لؤلؤية وحركة رفرفة ثلاثية الأبعاد.',
    defaultSignature: 'ahm3d.dev',
    accent: '#38bdf8',
  },
  {
    id: 'sakura-branch',
    filename: 'sakura_branch.py',
    url: `${BASE}assets/aistudio/sakura_branch.py?v=3`,
    title: 'غصن الساكورا المزهر',
    englishName: 'Sakura Branch',
    category: 'أزهار',
    description:
      'غصن كرز منحوت تكسوه أزهار ساكورا خماسية البتلات مع أسدية ذهبية وبتلات تتساقط بانسيابية تحت توهّج وردي ناعم.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f48fb1',
  },
  {
    id: 'lotus-pond',
    filename: 'lotus_pond.py',
    url: `${BASE}assets/aistudio/lotus_pond.py?v=3`,
    title: 'زهرة اللوتس المضيئة',
    englishName: 'Glowing Lotus Pond',
    category: 'أزهار',
    description:
      'ثلاث طبقات من بتلات اللوتس الوردية فوق أوراق زنبق زمردية وتموّجات ماء متّسعة مع قلب ذهبي مضيء.',
    defaultSignature: 'ahm3d.dev',
    accent: '#34d399',
  },
  {
    id: 'rose',
    filename: 'crimson_rose.py',
    url: `${BASE}assets/aistudio/crimson_rose.py?v=3`,
    title: 'الوردة القرمزية المخملية',
    englishName: 'Crimson Velvet Rose',
    category: 'أزهار',
    description:
      'وردة قرمزية بـ 22 طبقة بتلات مرتّبة حلزونيًا وساق مقوّس وأوراق مسنّنة مع إضاءة مخملية وذرات ضوء ذهبية.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fb4f68',
  },
  {
    id: 'snowy-pine',
    filename: 'snowy_pine.py',
    url: `${BASE}assets/aistudio/snowy_pine.py?v=3`,
    title: 'شجرة الصنوبر الثلجية',
    englishName: 'Snowy Pine Tree',
    category: 'أشجار',
    description:
      'شجرة صنوبر شتوية بطبقات أغصان مكسوة بالثلوج وأضواء دافئة ونجمة مضيئة وتساقط ثلج مستمر.',
    defaultSignature: 'ahm3d.dev',
    accent: '#6ee7b7',
  },
  {
    id: 'crystal-snowflake',
    filename: 'crystal_snowflake.py',
    url: `${BASE}assets/aistudio/crystal_snowflake.py?v=3`,
    title: 'ندفة الثلج البلورية',
    englishName: 'Crystal Snowflake',
    category: 'تلج',
    description:
      'بلورة ثلج سداسية متماثلة بأذرع ريشية ونقش جليدي متدرّج ودوران هادئ وسط غبار ثلجي لامع.',
    defaultSignature: 'ahm3d.dev',
    accent: '#7dd3fc',
  },
  {
    id: 'rose-bouquet',
    filename: 'rose_bouquet.py',
    url: `${BASE}assets/aistudio/rose_bouquet.py?v=1`,
    title: 'باقة الورد الملكية',
    englishName: 'Royal Rose Bouquet',
    category: 'باقات',
    description:
      'باقة فاخرة من ١١ وردة مخملية متعددة الطبقات ملفوفة بورق كريمي وفيونكة ساتان حمراء مع ذرات ذهب وبتلات متساقطة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fb7185',
  },
  {
    id: 'snowy-village',
    filename: 'snowy_village.py',
    url: `${BASE}assets/aistudio/snowy_village.py?v=1`,
    title: 'القرية الثلجية',
    englishName: 'Snowy Alpine Village',
    category: 'قرى',
    description:
      'أكواخ جبلية بأسقف ثلجية ونوافذ دافئة مضيئة وسط غابات الصنوبر تحت هلال وشفق قطبي ودخان مدافئ وتساقط ثلج مستمر.',
    defaultSignature: 'ahm3d.dev',
    accent: '#93c5fd',
  },
  {
    id: 'rainy-boat',
    filename: 'rainy_boat.py',
    url: `${BASE}assets/aistudio/rainy_boat.py?v=1`,
    title: 'قارب في بحر وأمطار',
    englishName: 'Rainy Sea Boat',
    category: 'مطر',
    description:
      'قارب شراعي خشبي بفانوس كهرماني دافئ يتأرجح فوق أمواج الليل المظلمة مع أمطار مائلة وتموّجات ماء وانعكاس قمر.',
    defaultSignature: 'ahm3d.dev',
    accent: '#38bdf8',
  },
  {
    id: 'rain-dance',
    filename: 'rain_dance.py',
    url: `${BASE}assets/aistudio/rain_dance.py?v=2`,
    title: 'رقصة تحت المطر',
    englishName: 'Dance in the Rain',
    category: 'رومانسي',
    description:
      'ثنائي يرقص الفالس تحت هالة عمود شارع دافئ في المطر مع فستان قرمزي متمايل وانعكاس مضيء على الأرض المبللة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fbbf24',
  },
  {
    id: 'rain-embrace',
    filename: 'rain_embrace.py',
    url: `${BASE}assets/aistudio/rain_embrace.py?v=1`,
    title: 'عناق تحت المطر',
    englishName: 'Embrace in the Rain',
    category: 'رومانسي',
    description:
      'ثنائي يتعانق بدفء تحت مظلة شفافة متوهجة وسط المطر مع قطرات تتساقط من أطرافها وأضواء بوكيه ليلية حالمة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#c084fc',
  },
  {
    id: 'lantern-release',
    filename: 'lantern_release.py',
    url: `${BASE}assets/aistudio/lantern_release.py?v=1`,
    title: 'إطلاق الفوانيس المضيئة',
    englishName: 'Lantern Release',
    category: 'رومانسي',
    description:
      'ثنائي على رصيف خشبي يطلقان فوانيس مضيئة في سماء الليل فوق بحيرة عاكسة بتموّجات لامعة ونجوم متلألئة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fbbf24',
  },
  {
    id: 'moonlit-swing',
    filename: 'moonlit_swing.py',
    url: `${BASE}assets/aistudio/moonlit_swing.py?v=1`,
    title: 'أرجوحة تحت القمر',
    englishName: 'Moonlit Swing',
    category: 'حالم',
    description:
      'ظل متأرجح تحت غصن صفصاف عتيق أمام قمر عملاق متوهج مع سحب عابرة وأوراق فضية ويراعات مضيئة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#a78bfa',
  },
  {
    id: 'violin-serenade',
    filename: 'violin_serenade.py',
    url: `${BASE}assets/aistudio/violin_serenade.py?v=1`,
    title: 'عزف الكمان الليلي',
    englishName: 'Violin Serenade',
    category: 'موسيقى',
    description:
      'عازف كمان تحت قوس حجري وإضاءة دافئة مع حركة انسيابية للقوس ونغمات مضيئة تتصاعد وسط غبار الضوء.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fb923c',
  },
  {
    id: 'campfire-stars',
    filename: 'campfire_stars.py',
    url: `${BASE}assets/aistudio/campfire_stars.py?v=1`,
    title: 'سهرة حول النار والنجوم',
    englishName: 'Campfire Under Stars',
    category: 'طبيعة',
    description:
      'ثنائي يجلسان قرب نار مخيم متوهجة وسط أشجار الصنوبر تحت درب التبانة مع شهاب عابر وشرر يتصاعد.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f97316',
  },
  {
    id: 'rooftop-city',
    filename: 'rooftop_city.py',
    url: `${BASE}assets/aistudio/rooftop_city.py?v=1`,
    title: 'فوق أسطح المدينة',
    englishName: 'Rooftop City Lights',
    category: 'رومانسي',
    description:
      'ثنائي على حافة سطح مطل على ناطحات سحاب مضيئة وقت الغسق مع سحب ملونة ومنارات أبراج وامضة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#38bdf8',
  },
  {
    id: 'train-window',
    filename: 'train_window.py',
    url: `${BASE}assets/aistudio/train_window.py?v=1`,
    title: 'رحلة القطار الليلي',
    englishName: 'Night Train Window',
    category: 'سفر',
    description:
      'مسافر قرب نافذة قطار مقوّسة بإنارة دافئة مع أضواء مدن مسرعة وقطرات مطر تنزلق على الزجاج تحت ضوء القمر.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f59e0b',
  },
  {
    id: 'lighthouse-storm',
    filename: 'lighthouse_storm.py',
    url: `${BASE}assets/aistudio/lighthouse_storm.py?v=1`,
    title: 'منارة في العاصفة',
    englishName: 'Lighthouse in Storm',
    category: 'بحر',
    description:
      'منارة ساحلية فوق صخرة عالية بحزمة ضوء ذهبية دوّارة تخترق المطر وأمواج البحر المتلاطمة وميض البرق.',
    defaultSignature: 'ahm3d.dev',
    accent: '#67e8f9',
  },
  {
    id: 'desert-caravan',
    filename: 'desert_caravan.py',
    url: `${BASE}assets/aistudio/desert_caravan.py?v=1`,
    title: 'قافلة تحت النجوم',
    englishName: 'Desert Caravan',
    category: 'صحراء',
    description:
      'قافلة جمال تسير فوق كثبان ذهبية تحت هلال عملاق مضيء ونجوم متلألئة مع فوانيس متأرجحة وغبار رمل لامع.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fcd34d',
  },
  {
    id: 'coffee-steam',
    filename: 'coffee_steam.py',
    url: `${BASE}assets/aistudio/coffee_steam.py?v=1`,
    title: 'فنجان قهوة والمطر',
    englishName: 'Coffee & Rain',
    category: 'دافئ',
    description:
      'طاولة مقهى دافئة قرب نافذة ممطرة مع فنجان قهوة يتصاعد بخاره بجانب شمعة مرتعشة وأضواء بوكيه ليلية.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fdba74',
  },
  {
    id: 'hot-air-balloon',
    filename: 'hot_air_balloon.py',
    url: `${BASE}assets/aistudio/hot_air_balloon.py?v=1`,
    title: 'منطاد الفجر الذهبي',
    englishName: 'Golden Dawn Balloon',
    category: 'مغامرة',
    description:
      'منطاد هواء ساخن مخطّط يطفو فوق قمم الجبال الضبابية وقت الشروق مع وهج اللهب وطيور محلّقة وسحب ناعمة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f472b6',
  },
  {
    id: 'warrior-princess',
    filename: 'warrior_princess.py',
    url: `${BASE}assets/aistudio/warrior_princess.py?v=1`,
    title: 'المحارب والأميرة',
    englishName: 'The Warrior & The Princess',
    category: 'رومانسي',
    description:
      'فارس مدرّع بعباءة قرمزية متموجة وسيف لامع يقف حارسًا بجانب أميرة بتاج ذهبي وفستان حريري أمام قمر عملاق وقلعة بعيدة مع بتلات ورد وشرر ذهبي.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fb4f68',
  },
  {
    id: 'ring-box',
    filename: 'ring_box.py',
    url: `${BASE}assets/aistudio/ring_box.py?v=2`,
    title: 'علبة الخاتم السحرية',
    englishName: 'Spinning Ring Box',
    category: 'رومانسي',
    description:
      'علبة مخملية قرمزية بإطار ذهبي تُفتح تدريجيًا ليخرج منها خاتم سوليتير ماسي ثلاثي الأبعاد يطفو ويدور باستمرار وسط شعاع ذهبي وبريق لامع.',
    defaultSignature: 'ahm3d.dev',
    accent: '#facc15',
  },
  {
    id: 'love-letter',
    filename: 'love_letter.py',
    url: `${BASE}assets/aistudio/love_letter.py?v=2`,
    title: 'رسالة حب مختومة بالشمع',
    englishName: 'Sealed Love Letter',
    category: 'رومانسي',
    description:
      'ظرف ورقي دافئ بجانب شمعة مرتعشة يتوهّج ختمه الشمعي على شكل قلب ثم يُفتح لتخرج رسالة حب وتعلو فوقها قلوب نابضة وبتلات ورد متطايرة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fb7185',
  },
  {
    id: 'red-string',
    filename: 'red_string.py',
    url: `${BASE}assets/aistudio/red_string.py?v=2`,
    title: 'خيط القدر الأحمر',
    englishName: 'Red String of Fate',
    category: 'رومانسي',
    description:
      'ثنائي يقفان على تلتين متقابلتين تحت هلال ونجوم الليل بينما يمتد بين أيديهما خيط أحمر متوهّج يلتقي في المنتصف ويتفتّح إلى قلب نابض وسط يراعات لامعة.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f43f5e',
  },
  {
    id: 'rodina-dedication',
    filename: 'rodina_dedication.py',
    url: `${BASE}assets/aistudio/rodina_dedication.py?v=8`,
    title: 'خيط القدر — Rodina',
    englishName: 'Rodina — Red String of Fate',
    category: 'رومانسي',
    description:
      'ثنائي يقفان على أرض مستوية تحت هلال ونجوم الليل بينما يصعد خيط القدر الأحمر من اليد اليسرى لينسج اسم Rodina بخط يدوي متصل ثم ينساب إلى اليد اليمنى ويلتف حولهما وهما يقتربان ويتعانقان.',
    defaultSignature: 'ahm3d.dev',
    accent: '#f43f5e',
  },
  {
    id: 'fairuz-portrait',
    filename: 'fairuz_portrait.py',
    url: `${BASE}assets/aistudio/fairuz_portrait.py?v=9`,
    title: 'بورتريه فيروز',
    englishName: 'Fairuz Portrait',
    category: 'بورتريه وفن',
    description:
      'بورتريه فيروز الأيقوني يُرسم تدريجيًا كلوحة فنية بخطوط ذهبية متوهجة ثم تُظلّل الخصلات والملامح وتُضاء النقاط والوجه والقرط بنفس التوهج الذهبي الوردي المتناغم مع اسم «فيروز» بالخط العربي.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fbbf24',
  },
  {
    id: 'new-year-2027',
    filename: 'new_year_2027.py',
    url: `${BASE}assets/aistudio/new_year_2027.py?v=3`,
    title: 'ليلة رأس السنة — 2026 ← 2027',
    englishName: 'New Year 2027 Celebration',
    category: 'مناسبات',
    description:
      'سماء ليلية فوق المدينة والماء مع ساعة ذهبية تدق اللحظات الأخيرة من 2026 حتى يتلاشى الرقم 6 إلى شرارات نجوم ويُضاء عام 2027 وسط ألعاب نارية متفجرة وانعكاسات ساحرة على الماء.',
    defaultSignature: 'ahm3d.dev',
    accent: '#fbbf24',
  },
  {
    id: 'tulip-video',
    filename: 'tulip_video.py',
    url: `${BASE}assets/aistudio/tulip_video.py?v=4`,
    title: 'باقة التوليب — فيديو frames()',
    englishName: 'Tulip Video (frames)',
    category: 'باقات',
    description:
      'يشغّل tulip_video.py مباشرة داخل Web Worker عبر numpy و pygame-ce (باستيراد tulip.py المحفوظ)، ويجلب الإطارات فقط من frames(): 280 إطارًا بدقة 720×1280 ومعدل 20 fps.',
    defaultSignature: '',
    accent: '#f472b6',
  },
];

export const DEFAULT_PYTHON_TEMPLATE = PYTHON_TEMPLATES[0];

const sourceCache = new Map<string, string>();

export function getPythonTemplateEntry(id: TemplateId): PythonTemplateEntry | undefined {
  return PYTHON_TEMPLATES.find((t) => t.id === id);
}

export async function loadPythonTemplateSource(entry: PythonTemplateEntry): Promise<string> {
  const cached = sourceCache.get(entry.url);
  if (cached !== undefined) {
    return cached;
  }
  const res = await fetch(entry.url, { cache: 'no-cache' });
  if (!res.ok) {
    throw new Error(`تعذر تحميل ملف بايثون (${res.status}): ${entry.url}`);
  }
  const text = await res.text();
  sourceCache.set(entry.url, text);
  return text;
}
