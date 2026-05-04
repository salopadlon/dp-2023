#include <QApplication>
#include "cloudrunner.hpp"

int main(int argc, char *argv[])
{
  QApplication app(argc, argv);
  CloudRunner w;
  w.show();
  return app.exec();
}