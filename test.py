
from absl import app
from src import numerov

def main(_):
  _ = numerov.compute_as_n_re(0.00001, 'square-well', 1.0, 1.0, True)

if __name__ == '__main__':
  app.run(main) 
