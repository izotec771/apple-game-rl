import argparse
from game import *
from generate_map import profile
from solver import solve

def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',default=str(MAP1)); p.add_argument('--trap',action='store_true'); args=p.parse_args()
    b,data=load_map(args.map); print('Witness score:',replay(b,data['solution'])); print('Profile:',profile(b,data['solution']))
    if args.trap:
        if 'trap' not in data:
            print('This map has no stored trap certificate.'); return
        trap=data['trap']; prefix_len=trap['witness_prefix']
        for rect in data['solution'][:prefix_len]: b,_=apply(b,RECT_INDEX[tuple(rect)])
        a=RECT_INDEX[tuple(trap['action'])]; assert canonical_mask(b)[a]
        nxt,_=apply(b,a); result=solve(nxt,limit=0)
        assert result['status']=='UNSOLVABLE',result
        print(f'Certified losing move after {prefix_len} witness moves: {trap["action"]}, remaining before move={np.count_nonzero(b)}; exact search visited {result["visited"]} states.')
if __name__=='__main__':main()
