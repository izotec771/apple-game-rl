"""Mouse-drag to remove apples; optionally watch PPO or the verified witness."""
import argparse
import numpy as np
import pygame as pg
from game import *

CELL=48; LEFT=24; TOP=82; WIDTH=COLS*CELL+2*LEFT; HEIGHT=TOP+ROWS*CELL+66

def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',default=str(MAP1)); p.add_argument('--mode',choices=['human','solution','model'],default='human'); p.add_argument('--model',default=str(ROOT/'models/latest.zip')); p.add_argument('--delay',type=int,default=350); p.add_argument('--stochastic',action='store_true'); args=p.parse_args()
    initial,data=load_map(args.map); model=env=None
    if args.mode=='solution': replay(initial,data['solution'])
    if args.mode=='model':
        import torch
        from sb3_contrib import MaskablePPO
        from env import AppleEnv
        torch.set_num_threads(2); env=AppleEnv(args.map); model=MaskablePPO.load(args.model,device='cpu')
    pg.init(); screen=pg.display.set_mode((WIDTH,HEIGHT)); pg.display.set_caption('Apple RL | Map1'); clock=pg.time.Clock(); font=pg.font.SysFont('consolas',22,bold=True); small=pg.font.SysFont('consolas',17)
    def reset():
        nonlocal board,score,step,mask,obs,selected,anchor,cursor,message,paused,next_at
        board=initial.copy(); score=step=0; mask=canonical_mask(board); selected=anchor=cursor=None; message=''; paused=False; next_at=pg.time.get_ticks()+max(args.delay,50)
        if env: obs,_=env.reset()
    board=score=step=mask=obs=selected=anchor=cursor=message=paused=next_at=None; reset()
    def cell(pos,clamp=False):
        x,y=pos; r=(y-TOP)//CELL; c=(x-LEFT)//CELL
        if clamp:return max(0,min(ROWS-1,r)),max(0,min(COLS-1,c))
        return (r,c) if 0<=r<ROWS and 0<=c<COLS else None
    def choose(action):
        nonlocal board,score,step,mask,obs,selected,message
        selected=tuple(map(int,RECTS[action]));
        if env:
            obs,reward,_,_,info=env.step(action); board=env.board.copy(); score=info['score']
        else: board,reward=apply(board,action); score+=reward
        step+=1; mask=canonical_mask(board); message=f'+{int(reward)} apples'
    running=True
    while running:
        for e in pg.event.get():
            if e.type==pg.QUIT: running=False
            elif e.type==pg.KEYDOWN:
                if e.key==pg.K_ESCAPE: running=False
                elif e.key==pg.K_r: reset()
                elif e.key==pg.K_SPACE: paused=not paused
            elif args.mode=='human':
                if e.type==pg.MOUSEBUTTONDOWN and e.button==1: anchor=cell(e.pos); cursor=anchor; selected=None
                elif e.type==pg.MOUSEMOTION and anchor is not None: cursor=cell(e.pos,True)
                elif e.type==pg.MOUSEBUTTONUP and e.button==1 and anchor is not None:
                    cursor=cell(e.pos,True); action=human_action(board,*anchor,*cursor)
                    if action is not None: choose(action)
                    else: message='Invalid: sum must be 10'
                    anchor=cursor=None
        now=pg.time.get_ticks()
        if args.mode!='human' and not paused and mask.any() and now>=next_at:
            if env: a,_=model.predict(obs,action_masks=env.action_masks(),deterministic=not args.stochastic); a=int(a)
            else: a=RECT_INDEX[tuple(data['solution'][step])]
            choose(a); next_at=now+max(args.delay,50)
        screen.fill((25,31,38))
        def text(s,x,y,f=small,color=(235,240,242)):screen.blit(f.render(s,True,color),(x,y))
        text(f'SCORE {score:3}/{N}   |   MOVES {step}   |   VALID {int(mask.sum())}',LEFT,14,font)
        text(f'MODE: {args.mode.upper()}   R: reset   SPACE: pause   ESC: exit',LEFT,48)
        for r in range(ROWS):
            for c in range(COLS):
                x=LEFT+c*CELL; y=TOP+r*CELL; v=int(board[r,c]); rect=pg.Rect(x+2,y+2,CELL-4,CELL-4)
                pg.draw.rect(screen,(45,54,64),rect,border_radius=6)
                if v:
                    pg.draw.circle(screen,(210,74,65),(x+CELL//2,y+CELL//2+2),18)
                    pg.draw.line(screen,(108,171,104),(x+24,y+8),(x+31,y+5),3)
                    img=font.render(str(v),True,(255,255,255)); screen.blit(img,img.get_rect(center=(x+24,y+25)))
        sel=selected
        if anchor is not None and cursor is not None:
            r,c=anchor; b,d=cursor; sel=(min(r,b),min(c,d),max(r,b),max(c,d)); r,c,b,d=sel
            message=f'Selection sum: {int(board[r:b+1,c:d+1].sum())}'
        if sel:
            r,c,b,d=sel; pg.draw.rect(screen,(115,223,152),pg.Rect(LEFT+c*CELL,TOP+r*CELL,(d-c+1)*CELL,(b-r+1)*CELL),3,border_radius=5)
        status='FULL CLEAR!' if score==N else 'NO VALID MOVES' if not mask.any() else 'PAUSED' if paused else message
        text(status,LEFT,TOP+ROWS*CELL+16,font,(115,223,152) if score==N else (235,240,242))
        pg.display.flip(); clock.tick(60)
    if env:env.close()
    pg.quit()
if __name__=='__main__':main()
