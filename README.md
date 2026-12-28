# 촬영 문서의 경계 검출과 투시 보정

LMS 표준 사진 20장에 기본 설정을 적용해 10장에서 사각형을 찾았다. 이 중 내부 표나 책상 윤곽도 있어 **엄격 성공률은 미확정**이다. [조건별 집계와 실패 사례](reports/analysis.md), [고정 결과](reports/results.csv), [180회 비교](reports/sweep.csv), [밝기 분포](figures/brightness.png)를 함께 참조한다.

## 새 복제본에서 실행

Python 3.13.5, OpenCV 4.12.0, NumPy 2.2.6, Matplotlib 3.10.7로 확인했다. 루트에서 Windows PowerShell 기준으로 실행한다. macOS와 Linux는 활성화 대신 .venv/bin/python을 사용해도 된다.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/fetch_data.py
python -m src.eda
python main.py --image data/raw/doc06.png --headless --blur 5 --low 50 --high 150
python evaluate.py --manifest data/manifest.csv --sweep
python report.py --reviews local/reviews.csv
python main.py --image data/raw/doc06.png
```

[공식 ZIP](https://download.codyssey.kr/cv19_test_images.zip)을 받지 못하면 `python scripts/fetch_data.py --zip 경로.zip`을 사용한다. 파일 순서와 해시가 같은 공식본만 기존 시각 태그를 쓴다. 직접 촬영한 자료는 새 복제본에서 받고 data/manifest.csv의 조건을 직접 입력한다. 카메라 각도 정보가 없어 45° 이상으로 단정하지 않았다. 2026-12-28 05:13 UTC에 20장 전체를 검증했다. 난수 표집은 없다. 콜라주, 반사, 크롭, 기울어진 영수증이 섞여 단순 6, 그림자 5, 복잡 6, 원근 3장으로 분류했다.

## 사용과 판정

headless는 output에 단계를 저장한다. 입력마다 --out을 달리하면 이전 결과와 구별된다. GUI는 Controls 창에서 k로 2k+1 커널을 정한다. low보다 high가 작으면 내부에서 low+1로 보정한다. s는 검출된 이진화 결과만 저장하고 q는 종료한다. --block은 3 이상 홀수, --c는 주변 가중 평균에서 뺄 값이다. GUI의 실제 트랙바·저장·종료는 수동 확인 대상이다.

각 행의 before 오버레이와 after 복원, data/raw의 원본을 나란히 확인한다. 결과를 한눈에 보려면 local/defaults.jpg를 연다. 예를 들어 doc06은 네 변을 찾았고 doc07은 책상을 포함했다. local/reviews.csv에 review를 success, partial, failure 중 하나로 바꾸고 reason에 근거를 쓴다. 미검토는 pending으로 둔다. `python report.py --reviews local/reviews.csv`로 ID와 원천 일치 여부를 검사해 집계한다. 검토 전 자동 검출 건수는 엄격 성공 수로 읽을 수 없다. local/trials.csv는 사후 실험용이다. 제출용 원본 사진은 제외했다.

10개 합성·검증 테스트에서 24개 순열, 동점, 잘못된 경로와 압축 항목, 공선·교차, 검은 화면, 알려진 투시의 코너 오차 5px 미만, 검토 오류를 확인했다. 순서 없는 점 집합은 정렬하고 이미 연결된 자기교차 윤곽은 거부한다. 보너스 웹캠·PDF·물리 비율 교정은 미구현이다.
