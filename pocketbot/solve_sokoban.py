"""
自動解 Sokoban：算出一台 Pocketbot 要怎麼走、怎麼推，才能把瓶蓋推到目標交叉點，
輸出成 make_plan.py 的步驟格式（N E S W / pN pE pS pW），可以直接燒進車子。

座標跟視覺系統一樣：交叉點 (x, y)，左上角 (0,0)，x 往右、y 往下；
方向 N = 畫面上方、E = 右、S = 下、W = 左（是「畫面上」的方向，不是車子自己的前方）。

用法
  # 1) 用相機：自動讀出車子（tag 42）的位置、朝向和所有瓶蓋，只要給目標
  python solve_sokoban.py --cam 0 --goals "2,0 3,0"
  python solve_sokoban.py --cam 0 --goals "2,0 3,0" --flash        # 算完直接燒錄

  # 2) 車子還沒貼 tag：瓶蓋用相機讀，車子的起點和朝向自己給
  python solve_sokoban.py --cam 0 --start 3,2 --heading W --goals "2,0"

  # 3) 完全不用相機（先在電腦上試）
  python solve_sokoban.py --start 3,2 --heading W --caps "2,1" --goals "2,0" --cols 5 --rows 4

規則（照 sokoban.c 的實際動作）
  - 車子只能沿著格線走，一次走一個交叉點。
  - 推：車子往前走進瓶蓋所在的交叉點，瓶蓋被推到再前面一格；前面那格要在場地內、而且沒有別的瓶蓋。
  - 不能拉瓶蓋，也不能穿過瓶蓋。
  - 180 度迴轉時車子是往右轉、數兩條線，所以右手邊那條路必須存在（場地邊緣可能沒有）。
  - 轉彎比較容易出錯，所以轉彎有額外成本：算出來的路線會盡量少轉彎。
"""
import argparse, heapq, os, sys, subprocess, itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_plan import DIRS, ORDER, parse, simulate, write_plan   # 沿用同學的格式和模擬

COST_MOVE = 1.0      # 走一格
COST_PUSH = 1.5      # 推一格（比走一格慢、也比較容易出錯）
COST_TURN90 = 0.8    # 轉 90 度
COST_TURN180 = 1.6   # 迴轉 180 度


def parse_nodes(s):
    out = []
    for tok in s.replace(';', ' ').split():
        x, y = tok.split(',')
        out.append((int(x), int(y)))
    return out


def solve(start, heading, caps, goals, cols, rows, max_states=500000):
    """Dijkstra。狀態 = (車子位置, 朝向, 瓶蓋位置)。回傳 [('MOVE'|'PUSH', 方向), ...] 或 None。"""
    caps = frozenset(caps); goals = frozenset(goals)
    inside = lambda p: 0 <= p[0] < cols and 0 <= p[1] < rows
    check_dead = len(caps) <= len(goals)            # 瓶蓋比目標多時，多的瓶蓋卡在哪都沒關係

    def dead(cs):
        """簡單的死局判斷：瓶蓋被推到邊上、而那條邊上沒有目標 → 永遠推不回來"""
        if not check_dead:
            return False
        for (x, y) in cs:
            if (x, y) in goals:
                continue
            if x in (0, cols - 1) and not any(g[0] == x for g in goals):
                return True
            if y in (0, rows - 1) and not any(g[1] == y for g in goals):
                return True
        return False

    def done(cs):
        return goals <= cs

    tie = itertools.count()
    s0 = (start, heading, caps)
    best = {s0: 0.0}
    prev = {s0: None}
    pq = [(0.0, next(tie), s0)]
    expanded = 0
    while pq:
        cost, _, s = heapq.heappop(pq)
        if cost > best.get(s, 1e18):
            continue
        pos, h, cs = s
        if done(cs):
            path = []
            while prev[s] is not None:
                s, act = prev[s]
                path.append(act)
            return path[::-1], cost, expanded
        expanded += 1
        if expanded > max_states:
            break
        for d in ORDER:
            turn = (ORDER.index(d) - ORDER.index(h)) % 4
            if turn == 2:
                rx, ry = DIRS[ORDER[(ORDER.index(h) + 1) % 4]]      # 右手邊
                if not inside((pos[0] + rx, pos[1] + ry)):
                    continue                                          # 迴轉會數錯線，不允許
            tc = 0 if turn == 0 else (COST_TURN180 if turn == 2 else COST_TURN90)
            dx, dy = DIRS[d]
            n = (pos[0] + dx, pos[1] + dy)
            if not inside(n):
                continue
            if n in cs:                                               # 推
                b = (n[0] + dx, n[1] + dy)
                if not inside(b) or b in cs:
                    continue
                ncs = (cs - {n}) | {b}
                if dead(ncs):
                    continue
                ns, act, c = (n, d, frozenset(ncs)), ('PUSH', d), COST_PUSH
            else:                                                     # 走
                ns, act, c = (n, d, cs), ('MOVE', d), COST_MOVE
            nc = cost + c + tc
            if nc < best.get(ns, 1e18):
                best[ns] = nc
                prev[ns] = (s, act)
                heapq.heappush(pq, (nc, next(tie), ns))
    return None, None, expanded


def to_moves(path):
    return ' '.join(d if op == 'MOVE' else 'p' + d for op, d in path)


ARROW = {'N': '^', 'E': '>', 'S': 'v', 'W': '<'}


def board(pos, h, caps, goals, cols, rows):
    """文字版的場地：R=車子（箭頭=朝向）、o=瓶蓋、x=目標、@=已經在目標上的瓶蓋"""
    lines = ['    ' + ' '.join(str(x) for x in range(cols))]
    for y in range(rows):
        row = []
        for x in range(cols):
            p = (x, y)
            if p == pos: row.append(ARROW[h])
            elif p in caps and p in goals: row.append('@')
            elif p in caps: row.append('o')
            elif p in goals: row.append('x')
            else: row.append('.')
        lines.append(f'  {y} ' + ' '.join(row))
    return '\n'.join(lines)


def replay(path, start, heading, caps, goals, cols, rows):
    pos, h, cs = start, heading, set(caps)
    print(board(pos, h, cs, goals, cols, rows))
    for i, (op, d) in enumerate(path, 1):
        dx, dy = DIRS[d]
        n = (pos[0] + dx, pos[1] + dy)
        if op == 'PUSH':
            cs.discard(n); cs.add((n[0] + dx, n[1] + dy))
        pos, h = n, d
        word = f'推瓶蓋往 {d}' if op == 'PUSH' else f'走到 {d}'
        print(f'\n第 {i} 步：{"p" + d if op == "PUSH" else d:3s}（{word}）→ 車子在 {pos}')
        print(board(pos, h, cs, goals, cols, rows))
    return cs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goals', required=True, help='目標交叉點，例如 "2,0 3,0"')
    ap.add_argument('--cam', type=int, help='用相機讀場地（field 資料夾要先做過 setup_field.py）')
    ap.add_argument('--image', help='用一張照片代替相機')
    ap.add_argument('--tag', type=int, default=42, help='車子的 AprilTag ID')
    ap.add_argument('--start', help='車子起點 x,y（沒貼 tag 時自己給）')
    ap.add_argument('--heading', choices=list(ORDER), help='車頭朝向：畫面上的 N/E/S/W（沒貼 tag 時自己給）')
    ap.add_argument('--caps', help='瓶蓋位置，例如 "2,1 1,1"（不用相機時給）')
    ap.add_argument('--cols', type=int, default=5)
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--id', type=int, default=1, help='車子編號（寫進 plan.h）')
    ap.add_argument('--flash', action='store_true', help='算完直接產生 plan.h 並燒錄')
    a = ap.parse_args()

    goals = parse_nodes(a.goals)
    start = tuple(map(int, a.start.split(','))) if a.start else None
    heading = a.heading
    cols, rows = a.cols, a.rows
    caps = parse_nodes(a.caps) if a.caps else []

    if a.cam is not None or a.image:
        caps, cols, rows, vstart, vheading = read_vision(a)
        if start is None or heading is None:
            if vstart is None:
                sys.exit(f'相機畫面裡找不到車子的 tag {a.tag}：請貼 tag，或用 --start x,y --heading N/E/S/W 自己給')
            start, heading = start or vstart, heading or vheading
        # 車子還沒貼 tag 的話，視覺會把車子當成瓶蓋 → 把起點那格的「瓶蓋」拿掉
        caps = [c for c in caps if c != start]
    if start is None or heading is None:
        sys.exit('要給 --start 和 --heading（或用 --cam 讓相機讀車子的 tag）')

    caps = sorted(set(caps))
    print(f'場地 {cols} x {rows} 個交叉點；車子在 {start} 朝 {heading}；瓶蓋 {caps}；目標 {sorted(goals)}')
    if len(caps) < len(goals):
        sys.exit(f'瓶蓋只有 {len(caps)} 個，目標有 {len(goals)} 個，不可能完成')
    for p in [start] + caps + goals:
        if not (0 <= p[0] < cols and 0 <= p[1] < rows):
            sys.exit(f'{p} 在場地外面（場地是 0~{cols - 1}, 0~{rows - 1}）')
    if start in caps:
        sys.exit('車子的起點上有瓶蓋')

    path, cost, n = solve(start, heading, caps, goals, cols, rows)
    if path is None:
        sys.exit(f'找不到解（搜尋了 {n} 個狀態）。可能瓶蓋卡在邊上或角落、或目標推不到。')
    moves = to_moves(path)
    pushes = sum(1 for op, _ in path if op == 'PUSH')
    turns = sum(1 for (op, d), h in zip(path, [heading] + [d for _, d in path]) if d != h)
    print(f'\n找到解：{len(path)} 步（推 {pushes} 次、轉彎 {turns} 次），搜尋了 {n} 個狀態')
    print(f'步驟：{moves}\n')
    replay(path, start, heading, caps, set(goals), cols, rows)

    print('\n用同學的 make_plan 再模擬檢查一次：')
    ok = simulate(parse(moves), start, caps, cols, rows, heading)
    print('檢查結果：', '沒問題' if ok else '有問題，請看上面的訊息')

    cmd = f'python make_plan.py --id {a.id} --heading {heading} --moves "{moves}" --flash'
    if a.flash:
        if not ok:
            sys.exit('模擬沒通過，不燒錄')
        write_plan(parse(moves), a.id, heading)
        subprocess.call([sys.executable, os.path.join(HERE, 'build.py'), 'flash'])
    else:
        print(f'\n要燒進車子的話，執行：\n  {cmd}\n（或在這個指令後面加 --flash）')


def read_vision(a):
    """拍一張照片（或讀照片），用同學的視覺系統讀出瓶蓋、場地大小，以及車子（如果有貼 tag）"""
    field = os.path.join(HERE, '..', 'field')
    sys.path.insert(0, field)
    cwd = os.getcwd(); os.chdir(field)
    import cv2, numpy as np
    from setup_field import load_undistort, open_camera, FIELD_FILE
    from robots import load_K
    import vision
    f = dict(np.load(FIELD_FILE)); und = load_undistort(); K = load_K()
    if a.image:
        im = cv2.imread(os.path.join(cwd, a.image) if not os.path.isabs(a.image) else a.image)
    else:
        cap = open_camera(a.cam)
        for _ in range(15):
            ok, im = cap.read()                       # 丟掉前幾張，等曝光穩定
        cap.release()
    state, vis, _ = vision.step(im, f, und, K)
    cv2.imwrite('solve_snapshot.jpg', vis)
    os.chdir(cwd)
    caps = [tuple(c['node']) for c in state['caps']]
    r = [r for r in state['robots'] if r['id'] == a.tag]
    vstart = vheading = None
    if r:
        r = r[0]
        vstart = (int(round(r['x'])), int(round(r['y'])))
        vheading = ORDER[int(round((90 - r['heading']) / 90)) % 4]
        print(f'視覺：車子 tag {a.tag} 在 ({r["x"]:.2f},{r["y"]:.2f}) 朝 {vheading}（{r["heading"]:.0f}°）')
    print(f'視覺：瓶蓋 {caps}（畫面存在 field/solve_snapshot.jpg）')
    return caps, int(f['cols']), int(f['rows']), vstart, vheading


if __name__ == '__main__':
    main()
