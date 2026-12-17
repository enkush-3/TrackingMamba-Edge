# TrackingMamba-Edge

**Монгол** · [English](docs/README.en.md)

Эхний кадр дээр мөрдөх объектоо сонгоно. TrackingMamba дараагийн кадр бүрд тухайн объектын байрлал, хэмжээг тооцоолж, хүрээг нь зурна.

Энэ төсөл [TrackingMamba](https://github.com/KustTeamWQW/TrackingMamba)-г санах ой багатай GPU дээр бодит цагт ажиллуулахаар сайжруулсан. GeForce MX450 дээр **Vim-Tiny** бүтэн VIRAT бичлэгийг кадр алгасалгүй боловсруулахад гурван давталтын медиан нь headless горимд **49.5 FPS**, HUD+Save горимд **46.0 FPS** байв. Шууд харуулах **31.5 FPS** нь өмнөх нэг удаагийн хэмжилт.

![MX450 дээрх Tiny болон Small загварын хурд. Бичлэг хадгалах үед харгалзан 46.0 болон 17.5 FPS хүрсэн.](docs/figures/mx450-throughput.svg)

## Эх загвар

2024 оны [TrackingMamba](https://github.com/KustTeamWQW/TrackingMamba) загварыг тайланд **TrackingMamba v1** гэж тэмдэглэв. Энэ төслийн **TrackingMamba-Edge** систем v1 дээр суурилсан. Багш загвар Vim-Small нь эх төслийн `TrackingMamba_ep0297.pth.tar` жинг ашигладаг.

Зохиогчид уулын ойд дроноор объект мөрдөхөд зориулсан [TrackingMambaV2](https://github.com/KustTeamWQW/TrackingMambaV2) сайжруулсан хувилбарыг гаргасан. Тайланд үүнийг **TrackingMamba v2** гэж тэмдэглэв. V2 нь дөрвөн чиглэлд дараалал уншиж, EinFFT болон өмнөх кадруудын мэдээллийг ашигладаг. Энд эх TrackingMamba болон Edge-ийг харьцуулсан. Код дахь `bimamba_type="v2"` нь Vision Mamba-ийн хоёр чиглэлт блокийг сонгоно.

## Гол сайжруулалтууд

- **Хурдасгал.** [Мөрдөх модуль](tracking/tracker/engine.py) эхний кадраас ялгасан шинжүүдийг кэшилж, CUDA Graph-ийг давтан ажиллуулж, видео унших, бичих үйлдлийг зэрэг гүйцэтгэнэ. Эдгээр өөрчлөлтөөр халхлалт илрүүлэх болон сэргээх горимыг асаахаас өмнө Tiny-ийн хурд 28.1-ээс 50.6 FPS хүрсэн.
- **Халхлалтын дараах сэргэлт.** [OcclusionGuard](tracking/exp/occlusion/guard.py) нь итгэлцлийн оноо болон Mamba-ийн хугацааны алхмын өөрчлөлтийг хамтад нь үнэлнэ. Объект халхлагдвал Калманы шүүлтүүр хөдөлгөөнийг нь таамаглаж, хайлтын бүс тэлнэ. Хоёр дараалсан кадрт объект илэрвэл мөрдөлтийг сэргээнэ.
- **Загварын мэдлэг шилжүүлэх сургалт.** [Жинг нь тогтмол байлгасан Vim-Small](tracking/exp/distillation/distiller.py) загварын оноо, хүрээ, шинжүүдийг ашиглан Vim-Tiny-г сургасан. Сургалтын үед ашигладаг шинж хувиргах давхаргыг хасахад Tiny 7.93 сая параметртэй.

## Суулгах

Bash команд болон Python API нэг сан ашиглана. **Python 3.12 буюу түүнээс дээш** хувилбар шаардлагатай. Үндсэн санг 3.12, 3.13 дээр, GPU мөрдөлтийн ажиллагааг Linux, Python 3.12, PyTorch 2.10, CUDA 12.8 орчинд хэмжсэн.

| Зорилго | Төслийн үндсэн хавтсаас ажиллуулах команд | Хамаарал |
| --- | --- | --- |
| Хөдөлгөөн, сэргэлт, үнэлгээ | `./install.sh base` | NumPy болон Python-ийн стандарт сан |
| Видео мөрдөх, загвар үнэлэх | `./install.sh tracking` | PyTorch, Vision Mamba-ийн сангууд, OpenCV |
| Өгөгдөл бэлтгэх, загвар сургах | `./install.sh training` | Мөрдөлтөд ашигладаг GPU сангууд |
| Лог, хэмжилтээс график гаргах | `./install.sh analysis` | pandas, matplotlib, seaborn, OpenCV |
| Бүх боломжийг ашиглах | `./install.sh all` | Сургалт болон шинжилгээний сангууд |

Суулгагч идэвхтэй виртуал орчныг ашиглана. Идэвхтэй орчингүй бол `.venv/` үүсгэнэ. Шинэ орчинд Python 3.13 сонгохын тулд `PYTHON=python3.13 ./install.sh base` гэж ажиллуулна. GPU ашиглахад тухайн Python хувилбарт тохирох PyTorch, Mamba шаардлагатай. Bash скриптүүд `.venv/`-ийг автоматаар танина.

### Командууд

Командуудыг төслийн үндсэн хавтсаас ажиллуулна. Скрипт бүр [scripts/_common.sh](scripts/_common.sh)-ийг автоматаар дуудаж, төслийн зам болон Python орчныг сонгон, `tiny` эсвэл `small` нэрийг тохирох TOML файлтай холбоно.

- [Мөрдөлт](scripts/tracking/) видео дээр ажиллана.
- [Сургалт](scripts/training/) өгөгдөл бэлтгэж, шавь загварыг сургана.
- [Үнэлгээ](scripts/evaluation/) нарийвчлал, хурдыг хэмжиж, үр дүнг графикаар харуулна.

### Видео дээр объект мөрдөх

`./install.sh tracking` командаар GPU сангуудыг суулгана. Суулгагч одоо байгаа PyTorch-ийг ашиглах эсвэл CUDA 12.8-д тохирох багц суулгана. Өөр CUDA хувилбар ашиглавал тохирох PyTorch болон torchvision-ийг урьдчилан суулгана. Mamba өргөтгөлүүдийг эх кодоос хөрвүүлэхэд тохирох CUDA Toolkit шаардлагатай. Бэлтгэсэн орчинд `python -m pip install --no-build-isolation '.[tracking]'` ашиглаж болно.

### Загварын жинг сонгох

[Сургасан Vim-Tiny жин](weights/checkpoints/vim-tiny_s2t_ep036_iou80p81_bs32.pth) төсөлд багтсан. Vim-Small-аар мөрдөхөд багш загварын жинг, Tiny-г сургахад урьдчилан сургасан хоёр жинг тусад нь татна.

| Төслийн үндсэн хавтаснаас тооцсон зам | Зориулалт |
| --- | --- |
| `weights/pretrained/TrackingMamba_ep0297.pth.tar` | Vim-Small мөрдөлт болон багш загварын жин. Зохиогчдын [Baidu Netdisk түгээлт](https://pan.baidu.com/s/1nqiHEmr0yKuaMsQtEfqnNQ?pwd=3msn)-ээс татаж, код `3msn`-ийг оруулан задлаад энэ замд хадгална. |
| `weights/pretrained/vim_t_midclstok_ft_78p3acc.pth` | Tiny сургалтад хэрэглэх [Hugging Face checkpoint](https://huggingface.co/hustvl/Vim-tiny-midclstok/blob/main/vim_t_midclstok_ft_78p3acc.pth). Татаж аваад энэ замд хадгална. |
| `weights/checkpoints/vim-tiny_s2t_ep036_iou80p81_bs32.pth` | Төсөлд багтсан Tiny жин |

[Tiny тохиргоогоор](configs/vim_tiny.toml) эхлэхдээ видеоны замыг өөрийн файлаар солино. Эхний кадрт объектоо хулганаар хүрээлж, Enter дарна.

```bash
./scripts/tracking/track.sh tiny --video /path/to/video.mp4
```

Графикт ашигласан VIRAT бичлэг дээр хурдыг дараах командаар хэмжинэ. `--bbox`-ийн дөрвөн тоо нь зүүн дээд булангийн x, y координат, өргөн, өндөр юм. Эдгээр утга зөвхөн энэ бичлэгт тохирно.

```bash
./scripts/tracking/track.sh tiny \
  --video ../datasets/video/VIRAT_S_010204_05_000856_000890.mp4 \
  --bbox 818 453 54 164 --no-display --no-hud --no-skip --warmup 20
```

`--save` нэмбэл видео болон хүрээний координатуудыг `output/tracking_results/` дотор хадгална. Ижил бүтэцтэй загварын өөр жинг `--checkpoint /path/to/file.pth` гэж зааж болно.

### Өөрийн Python програмд ашиглах

API нь `(өндөр, өргөн, 3)` хэмжээтэй, `uint8` төрлийн RGB NumPy массив хүлээн авна. OpenCV-ийн BGR кадрыг `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` гэж хөрвүүлнэ. Видео урсгал бүрд нэг Tracker үүсгэнэ. `initialize`-ийг дахин дуудахад эх загвар дүрсийг сольж, хөдөлгөөний түүхийг цэвэрлэнэ.

`checkpoint`-ийг орхивол тохиргоонд заасан жинг ашиглана. Wheel багцад үндсэн TOML файлууд багтана. Эх кодоос ажиллуулахад төслийн үндсэн хавтас, wheel суулгасан үед одоогийн хавтас ажлын зам болно. Импортын өмнө `TRACKINGMAMBA_ROOT` болон `TRACKINGMAMBA_CHECKPOINT_DIR` хувьсагчаар ажлын зам, жингийн хавтсыг өөрчилж болно.

### Кодын бүтэц

Төслийн нэмэлт аргуудыг [tracking/exp/](tracking/exp/) дотор бүлэглэсэн. Таван горимд ижил загвар болон мөрдөлтийн үндсэн давталтыг ашиглана.

| Нэмэлт арга | Код | Хэрэглээ |
| --- | --- | --- |
| Тоон нарийвчлал, CUDA Graph, кэш, асинхрон видео | [exp/acceleration](tracking/exp/acceleration/) | Мөрдөлт, сургалт |
| Калманы таамаглал, кадр алгасалт | [exp/motion](tracking/exp/motion/) | Хөдөлгөөн тооцоолох |
| Халхлалт илрүүлэх, хайлтын бүс тэлэх, сэргээх | [exp/occlusion](tracking/exp/occlusion/) | Мөрдөлт, NumPy програм |
| Vim-Small-аас Vim-Tiny-д мэдлэг шилжүүлэх, алдагдлын функц | [exp/distillation](tracking/exp/distillation/) | Сургалт |

| Үндсэн модуль | Үүрэг |
| --- | --- |
| [scripts](scripts/) | Bash командууд. Сонголтуудыг `--help`-ээр харна. |
| [tracker](tracking/tracker/) | API, кадрын үр дүн, мөрдөлтийн давталт, видео оролт |
| [models](tracking/models/) | Vision Mamba, таамаглах давхарга, жин ачаалах |
| [processing](tracking/processing/) болон [inference](tracking/inference/) | Зураг тайрах, хүрээ тооцох, төхөөрөмж сонгох, PyTorch нийцэл |
| [data](tracking/data/) болон [training](tracking/training/) | Өгөгдөл бэлтгэх, түүвэрлэх, сургах, баталгаажуулах, жин хадгалах |
| [evaluation](tracking/evaluation/) | Үнэлгээ, хурдны хэмжилт, тайлан |
| [config](tracking/config/) болон [utils](tracking/utils/) | TOML тохиргоо, дэлгэцийн тайлбар, лог |

Програмдаа `from trackingmamba import Tracker` гэж импортлоно. Файл тус бүрийн [шинэ замыг эндээс](tracking/exp/README.md) харна.

## Туршилтын үр дүн

### GeForce MX450 дээрх хурд

FP32 горимд загвар бүрийн сэргээх тохиргоог ашиглан 583 кадр боловсруулж, эхний 20 кадрыг хугацааны тооцооноос хассан. Tiny-ийн утгууд гурван бүтэн давталтын медиан; Small-ын 17.9 FPS болон Live Display-ийн утгууд тус бүр өмнөх нэг удаагийн хэмжилт. Headless үед дэлгэц, мэдээлэл давхарлах, видео хадгалах үйлдлүүд унтраалттай.

| Загвар | Параметр | Headless FPS | Кадрын хугацаа (P95) | GPU санах ойн оргил хэрэглээ |
| --- | ---: | ---: | ---: | ---: |
| Vim-Small | 29.28 M | 17.9 | 56.4 ms | 384 MiB |
| Vim-Tiny | 7.93 M | 49.5 | 21.2 ms | 297 MiB |

### LaSOT Person дээрх нарийвчлал

GeForce RTX 5060 дээр BF16 горимд `person-3`, `4`, `5`, `8`, `13` гэсэн таван дарааллын 14,146 кадр, найман халхлалтыг кадр алгасалгүй нэг удаа боловсруулсан. Үр дүн зөвхөн энэ дэд олонлогт хамаарна.

| Загвар | Хамгаалалт | Амжилтын AUC | 20 пикселийн нарийвчлал | Дундаж IoU | Сэргээсэн тохиолдол |
| --- | --- | ---: | ---: | ---: | ---: |
| Vim-Small | Унтраасан | 72.31% | 80.17% | 72.46% | 6/8 |
| Vim-Small | Асаасан | 70.67% | 77.36% | 70.81% | 7/8 |
| Vim-Tiny | Унтраасан | 60.82% | 70.46% | 60.83% | 3/8 |
| Vim-Tiny | Асаасан | 61.05% | 70.05% | 61.06% | 3/8 |

Хамгаалалтыг асаахад Small нэг халхлалтаас нэмж сэргэсэн ч AUC 1.64 нэгж хувиар буурсан. Tiny-ийн AUC 0.23 нэгж хувиар өсөж, сэргээсэн тохиолдлын тоо хэвээр үлдсэн. Энэ туршилтад VIRAT-д загвар тус бүрээр тохируулахаас өмнөх нийтлэг босгыг ашигласан.

## Өгөгдөл бэлтгэх, сургах, үнэлэх

Өгөгдлийн үндсэн зам `../datasets`. Өөр хавтас ашиглах бол `TRACKINGMAMBA_DATA_DIR`-ийг тохируулна. [Өгөгдөл унших код](tracking/data/scanners.py) дараах бүтэцтэй ажиллана.

```text
../datasets/
├── raw/
│   ├── MOT17/<sequence>/{seqinfo.ini,gt/gt.txt,img1/}
│   ├── MOT20/<sequence>/{seqinfo.ini,gt/gt.txt,img1/}
│   ├── GOT-10k/train/<sequence>/
│   └── Person/person-<id>/{groundtruth.txt,img/,...}
└── video/
```

### Эх өгөгдлийг бэлдэх ба төсөлд ашиглах

Эх dataset-үүдийг Hugging Face-д хуулж байршуулах шаардлагагүй. Хэрэглэгч dataset бүрийг тухайн эх сурвалжийн нөхцөл, лицензийн дагуу өөрөө татаж/зөвшөөрөл авч, архивыг задалж дээрх `raw/` бүтцэд байрлуулна. Төслийн scanner эх annotation-ийг уншдаг тул crop зураг эсвэл нэгтгэсэн annotation урьдчилан үүсгэх шаардлагагүй. Фолдерын нэр, annotation файл танигдахгүй бол scanner sequence-ийг алгасах тул эхлээд `--dry-run` тайланг шалгана.

| Dataset | Хүлээгдэх бүтэц, person сонголт |
| --- | --- |
| MOT17 / MOT20 | `raw/MOT17/<sequence>/` эсвэл `raw/MOT20/<sequence>/` дотор `seqinfo.ini`, `gt/gt.txt`, `img1/` байна. `seqinfo.ini`-ийн дагуух зургууд зургаан оронтой frame дугаар, өргөтгөлтэй байх ёстой. Код MOTChallenge мөрөөс `conf == 1`, `class_id == 1` буюу pedestrian track-уудыг сонгоно. |
| GOT-10k | `raw/GOT-10k/train/<sequence>/` дотор `meta_info.ini`, `groundtruth.txt`, найман оронтой дугаартай JPG кадрууд байна. `meta_info.ini`-д `person` гэсэн ангилалтай sequence-ийг л авна. `groundtruth.txt`-ийн хайрцаг `[x,y,w,h]`; `absence.label` болон `cover.label` байвал харагдацад ашиглана. |
| LaSOT Person | `raw/Person/person-<id>/` дотор `groundtruth.txt`, `img/` дахь найман оронтой JPG кадрууд, боломжтой бол `full_occlusion.txt`, `out_of_view.txt` байна. `groundtruth.txt`-ийн хайрцаг `[x,y,w,h]`. Энэ төсөл LaSOT Person-ийг тусдаа test талд ашигладаг. |

Төслийн preprocessing нь `configs/prepare.toml`-д заасан эхүүдийн annotation-ийг уншиж, bounding box-ийг зургийн хүрээнд багтаан засаж, visibility, хэмжээ, sequence уртын шалгуур хэрэглэнэ. Одоогийн тохиргоонд сургалт/баталгаажуулалтын эх нь MOT17, MOT20, GOT-10k; test эх нь LaSOT Person. Сургалт ба validation-ийг sequence түвшинд ойролцоогоор 80/20 хувааж, ижил sequence хоёр талд орохоос сэргийлнэ. Үндсэн босгууд нь visibility 0.15–1.0, хайрцаг хамгийн багадаа 16×24 пиксел, зургийн талбайн 0.05%-иас багагүй, sequence бүрт 15-аас доошгүй үлдсэн кадр. Test sequence-ийн хамрах хүрээг хадгалахын тулд visibility болон жижиг хайрцгийн босго хэрэглэхгүй; хүчингүй хайрцгийг л хасна.

`prepare.sh` зурагнуудыг өөр газар хуулж бэлэн crop dataset үүсгэдэггүй. Харин `data/manifests/{train,val,test}_person.json` дотор эх зургийн зам, frame дугаар, `[x,y,w,h]` хайрцаг, visibility болон split-ийг заасан хөнгөн жагсаалт гаргана. `PersonPairDataset` эдгээр жагсаалтыг уншаад сургалтын үед frame-уудыг ачаалж, нэг track-аас template/search хос сонгоно. Код template-ийг 128×128, search зургийг 256×256 болгон crop/normalize хийж, сургалтын үед jitter, өнгөний өөрчлөлт, хэвтээ эргүүлэлт хэрэглэнэ; crop файлууд дискэнд тусад нь хадгалагдахгүй.

```bash
# Эхлээд зам, annotation, үлдэх өгөгдлийн хэмжээг шалгана; manifest бичихгүй.
./scripts/training/prepare.sh --dry-run
# Тайлан зөв бол гурван manifest үүсгэнэ.
./scripts/training/prepare.sh
```

Dataset нэмэх/хасахдаа `configs/prepare.toml` дахь `train_val_sources` эсвэл `test_sources`-ийг өөрчилнө. LaSOT-ийг сургалтад оруулах бол train/validation жагсаалтад нэмнэ. Анхны manifest-ийг дарахгүйн тулд туршихдаа `--set paths.output_manifest_dir=data/preview` гэж тусдаа хавтас заа. Шинэ төрлийн эх dataset дэмжихэд зөвхөн фолдер нэр солих хангалтгүй: annotation форматад таарсан scanner бичээд `tracking/data/scanners.py`-ийн `scan_source()` dispatch-д холбох хэрэгтэй.

[Эх үүсвэр болон шүүлтүүрээ](configs/prepare.toml) шалгаж, эхлээд `--dry-run` горимыг ажиллуулна. Байхгүй эх үүсвэрийг алгасдаг тул дутуу өгөгдлөөр жагсаалт үүсгэвэл хуваалт өөрчлөгдөж, `data/manifests/` дэх файлууд дарагдаж болно. Тусдаа хадгалахад `--set paths.output_manifest_dir=data/preview` ашиглана.

```bash
./scripts/training/prepare.sh --dry-run
# Эх үүсвэрийг шалгасны дараа өгөгдлийн гурван жагсаалтыг үүсгэнэ.
./scripts/training/prepare.sh
```

### Vim-Tiny загварыг сургах

Сургалтад `weights/pretrained/` доторх хоёр жинг ашиглана. [Үндсэн тохиргоо](configs/finetune_s2t.toml) 35 эпохтой. Төсөлд багтсан жинг дараах тохиргоогоор 40 эпох сургасан.

```bash
./scripts/training/train.sh \
  --set train.total_epochs=40 --set train.grad_accum_steps=1 \
  --set data.val_samples=3000 --set optimizer.head_lr=0.00032 \
  --set optimizer.backbone_lr=0.000065 --set loss.kd_feat_weight=0.5
```

Баталгаажуулах хос дүрсний хамгийн өндөр IoU нь **36-р эпохт 80.81%** байв. LaSOT хүснэгтэд бүтэн видео дарааллын үнэлгээг үзүүлсэн.

![Vim-Tiny сургалтын 40 эпохийн IoU. Дөрөвдүгээр эпохоос суурь сүлжээг сургаж эхэлсэн.](docs/figures/tiny-validation.svg)

Шинэ жинг `output/checkpoints/s2t/<run>/models/` дотор хадгална. Сонгосон файлаа `--checkpoint`-оор заах эсвэл `weights/checkpoints/` руу хуулж, `configs/vim_tiny.toml` дахь `model.checkpoint`-д нэрийг нь өгнө. Тусад нь хуулсан жинд сургалтын шилдэг таван жинг хадгалах дүрэм үйлчлэхгүй.

### Мөрдөлтийг үнэлэх

Доорх команд LaSOT дээр хэрэглэсэн анхны босгуудыг ашиглана. Small загварыг үнэлэхдээ `tiny`-г `small` болгоно. Сэргээх горимыг унтраахдаа `--no-guard` нэмнэ.

```bash
./scripts/evaluation/evaluate.sh tiny --no-skip \
  --sequences person-3 person-4 person-5 person-8 person-13 \
  --set mamba_sensor.dt_anomaly_thresh=2.5 \
  --set tracker.occlusion_guard.occ_score_thresh=0.45 \
  --set tracker.occlusion_guard.soft_occ_score_thresh=0.60 \
  --set tracker.occlusion_guard.recover_score_thresh=0.62 \
  --set tracker.occlusion_guard.velocity_damping=0.90 \
  --set 'tracker.occlusion_guard.search_scale_steps=[4.0,5.0,6.0]'
```

Дараалал бүрийн CSV болон нэгтгэсэн JSON файл `output/benchmarks/sot_eval/` дотор үүснэ. Түүхий өгөгдөл, лог болон бусад загварын жинг Tiny загвараас тусад нь хадгална. [Төслийн тайлан](docs/report/main.pdf)

## Харьцуулалт болон тайлан

| Команд | Зориулалт |
| --- | --- |
| `./scripts/evaluation/benchmark.sh tiny --video clip.mp4 --bbox 100 200 50 120` | Нэг бичлэг дээр таван горим харьцуулна. Координатаа өөрийн бичлэгт тааруулна. |
| `./scripts/evaluation/benchmark.sh upstream --upstream-root ../TrackingMamba-upstream` | Эх TrackingMamba-г өөрийнх нь Python орчинд хэмжинэ. |
| `./scripts/evaluation/analyze.sh` | Лог болон хэмжилтээс хүснэгт, график гаргана. |
| `./scripts/evaluation/analyze.sh mx450` | MX450-ийн туршилтын логуудаас тайланг дахин үүсгэнэ. |

Таван горимд ижил жин болон объектын анхны хүрээг ашиглана.

| Горим | Ажиллах арга |
| --- | --- |
| Eager baseline | Кадр бүрийг дараалан боловсруулна. |
| Optimized inference | CUDA Graph, кэш, асинхрон видео ашиглана. |
| Occlusion recovery | Оновчилсон горимд мэдрэгч болон халхлалтын дараах сэргэлтийг нэмнэ. |
| Frame skipping | Мэдрэгч болон Калманы шүүлтүүр ашиглаж, тогтвортой үед кадр алгасна. |
| Recovery + skipping | Сэргэлт болон кадр алгасалтыг хамтад нь ашиглана. |

Эх загвартай харьцуулахдаа [суулгах заавар](https://github.com/KustTeamWQW/TrackingMamba)-ын дагуу тусдаа хавтаст эх төслийг бэлтгэнэ. `--upstream-root`-оор хавтсыг, `--video` болон `--bbox X Y W H`-аар бичлэг, хүрээг заана. Үр дүн `output/benchmarks/upstream/` дотор `upstream_bench.json`, `upstream_ref.json` нэрээр хадгалагдана. Хэмжсэн хамгийн их зөрүүг тайланд оруулахад `./scripts/evaluation/analyze.sh --upstream-parity-diff PIXELS` ашиглана.

Тайлангууд `output/benchmarks/` дотор үүснэ. Анхны туршилтын лог болон бичлэгүүд дотоодод хадгалагдана. Хос бичлэг байхгүй үед кадрын харьцуулалтыг алгасна.

## Эх сурвалж

Эх загвар, өгүүллийн зохиогчид нь Qingwang Wang, Liyao Zhou, Pengcheng Jin, Xin Qu, Hangwei Zhong, Haochen Song, Tao Shen нар юм. Дээрх хэмжилтүүдийг энэ төслийн хүрээнд хийсэн.

- [TrackingMamba: Visual State Space Model for Object Tracking](https://doi.org/10.1109/JSTARS.2024.3458938), IEEE JSTARS, 2024
- [TrackingMambaV2: UAV visual object tracking in mountain jungle](https://doi.org/10.1109/MGRS.2026.3689819), IEEE Geoscience and Remote Sensing Magazine, 2026
- [TrackingMamba эх код](https://github.com/KustTeamWQW/TrackingMamba) · [OSTrack](https://github.com/botaoye/OSTrack) · [Mamba](https://github.com/state-spaces/mamba) · [Vision Mamba](https://github.com/hustvl/Vim)
