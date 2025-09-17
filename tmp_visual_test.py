import os
from agent.misc_agent import run_visualization_task
import pandas as pd
# create dummy dataframe
pdf = pd.DataFrame({'scheduled_quantity':[1,2,3,4,5,10,100,200,300,400], 'other':[5,4,3,2,1,0,10,20,30,40]})
res = run_visualization_task(None, 'plot scheduled_quantity', pdf, os.path.join(os.getcwd(),'data_storage'))
print('RES:', res)
# list files
out_dir = res.get('visualization_dir')
if out_dir and os.path.exists(out_dir):
    for f in os.listdir(out_dir):
        print('FILE:', os.path.abspath(os.path.join(out_dir,f)))
else:
    print('NO_DIR')
