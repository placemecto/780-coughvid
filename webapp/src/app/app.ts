import { Component } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';

@Component({
  selector: 'app-root',
  imports: [RouterLink, RouterLinkActive, RouterOutlet],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App {
  protected readonly links = [
    ['/about', 'About'],
    ['/logistic-regression', 'Logistic Regression'],
    ['/svm', 'SVM'],
    ['/mlp', 'MLP'],
    ['/summary', 'Summary'],
  ];
}
