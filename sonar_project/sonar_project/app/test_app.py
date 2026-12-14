import sys, json
from pathlib import Path
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=600).run()
print('initial exceptions:', [e.value for e in at.exception]); print('success msgs:', [m.value for m in at.success])
btn=[b for b in at.sidebar.button if 'Train' in b.label][0]; btn.click().run()
print('after train exceptions:', [e.value for e in at.exception]); print([m.value for m in at.success][-1:])
res=at.session_state['results']
nb={k:json.load(open(str(Path(__file__).parent.parent / 'results') + '/'+k+'.json')) for k in ['logistic_regression','svm_linear','svm_rbf','knn','decision_tree','ann']}
m={'Logistic Regression':'logistic_regression','SVM (Linear)':'svm_linear','SVM (RBF)':'svm_rbf','KNN':'knn','Decision Tree':'decision_tree','ANN':'ann'}
for k,v in res.items():
    n=nb[m[k]]; print(f"{k:20s} app train {v['train_acc']:.4f} test {v['test_acc']:.4f} | nb train {n['train_acc']:.4f} test {n['test_acc']:.4f} | missed app {v['cm'][1,0]} nb {n['mines_missed']} flagged app {v['cm'][0,1]} nb {n['rocks_flagged_as_mine']}", 'MATCH' if abs(v['train_acc']-n['train_acc'])<1e-6 and abs(v['test_acc']-n['test_acc'])<1e-6 else 'DIFF')
# detailed analysis: every model incl. Decision Tree
for name in res:
    at.selectbox[0].select(name).run()
    if at.exception: print('EXC in detailed analysis', name, [e.value for e in at.exception])
print('detailed analysis ok for all models' if not at.exception else 'detailed analysis errors')
# live prediction
for name in ['KNN','ANN','Decision Tree']:
    at.selectbox[1].select(name).run()
    pb=[b for b in at.button if 'Predict' in b.label][0]; pb.click().run()
    print('predict', name, 'exc', [e.value for e in at.exception], [c.value for c in at.caption][-2:])
# custom protocol
at.sidebar.radio[1].set_value('Custom shared split').run(); print('custom radio exc',[e.value for e in at.exception], [w.value[:60] for w in at.warning])
[b for b in at.sidebar.button if 'Train' in b.label][0].click().run(); print('custom train exc',[e.value for e in at.exception])
print({k:(round(v['train_acc'],3),round(v['test_acc'],3),v['n_test']) for k,v in at.session_state['results'].items()})
